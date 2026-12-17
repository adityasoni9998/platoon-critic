"""Prepare multi-harness NVIDIA Open-SWE-Traces rollouts for the offline critic."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

DATASET = "nvidia/Open-SWE-Traces"
DEFAULT_OUT = Path("/tmp/platoon-critic/open-swe-traces")
MODELS = {
    "minimax_m25": "MiniMax-M2.5",
    "qwen35_122b": "Qwen3.5-122B",
    "qwen36_27b": "Qwen3.6-27B",
    "qwen38_27b": "Qwen3.8-27B",
    "deepseek_v4_flash_0731": "DeepSeek-V4-Flash-0731",
}
UNSEEN = MODELS["deepseek_v4_flash_0731"]
ACTORS = [m for m in MODELS.values() if m != UNSEEN]
SEED = 42
TRAIN = "train"
VAL1 = "val-unseen-actor-seen-task"
VAL2 = "val-unseen-actor-unseen-repo"
VAL3 = "val-seen-actor-unseen-task-seen-repo"
VAL4 = "val-seen-actor-unseen-repo"
SPLITS = [TRAIN, VAL1, VAL2, VAL3, VAL4]


@dataclass(frozen=True, slots=True)
class Trial:
    tid: str
    issue: str
    repo: str
    actor: str
    harness: str
    reward: int


def split_trials(trials: list[Trial], per_actor: int = 10_000, val_size: int = 500) -> dict[str, list[Trial]]:
    """Fix validation issues before looking at rewards. Use at most one attempt per actor and issue in training."""
    if per_actor % 2 or val_size % len(ACTORS) or not 0 < val_size <= per_actor // 2:
        raise ValueError("Need even actor quotas and equal validation counts for the seen actors")
    rng = random.Random(SEED)
    by_actor = {actor: defaultdict(list) for actor in MODELS.values()}
    repos = {}
    for t in trials:
        if repos.setdefault(t.issue, t.repo) != t.repo:
            raise ValueError(f"Inconsistent repository for {t.issue}")
        by_actor[t.actor][t.issue].append(t)

    common = set.intersection(*(set(tasks) for tasks in by_actor.values()))
    by_repo = defaultdict(list)
    for issue in sorted(common):
        by_repo[repos[issue]].append(issue)
    order = sorted(by_repo)
    rng.shuffle(order)
    excluded = set()
    held = []
    pairs = []
    for repo in order:
        tasks = by_repo[repo]
        if len(held) < val_size:
            excluded.add(repo)
            held.extend(rng.sample(tasks, min(len(tasks), val_size - len(held))))
        elif len(tasks) >= 2:
            pairs.append(rng.sample(tasks, 2))
            if len(pairs) == val_size:
                break
    if len(pairs) != val_size:
        raise ValueError("Insufficient shared issues and repositories for the requested split")
    anchors, novel = zip(*pairs, strict=True)
    reserved = set(novel)

    def panel(issues, actors):
        assignments = actors * (val_size // len(actors))
        rng.shuffle(assignments)
        return [rng.choice(by_actor[a][k]) for a, k in zip(assignments, issues, strict=True)]

    splits = {
        TRAIN: [],
        VAL1: panel(anchors, [UNSEEN]),
        VAL2: panel(held, [UNSEEN]),
        VAL3: panel(novel, ACTORS),
        VAL4: panel(held, ACTORS),
    }
    for actor in ACTORS:
        tasks = by_actor[actor]
        # Every seen issue is present for each training actor. All other attempts on novel issues stay out.
        chosen = {k: rng.choice(tasks[k]) for k in anchors}
        candidates = [k for k in sorted(tasks) if k not in reserved and k not in chosen and repos[k] not in excluded]
        rng.shuffle(candidates)
        remaining = {r: per_actor // 2 - sum(t.reward == r for t in chosen.values()) for r in (0, 1)}
        for k in candidates:
            if not any(remaining.values()):
                break
            eligible = [t for t in tasks[k] if remaining[t.reward]]
            if eligible:
                t = rng.choice(eligible)
                chosen[k] = t
                remaining[t.reward] -= 1
        if len(chosen) != per_actor:
            raise ValueError(f"Not enough distinct issues for {actor}, missing {remaining}")
        splits[TRAIN].extend(chosen.values())
    return splits


def index(paths: list[Path]) -> list[Trial]:
    trials = []
    seen = set()
    columns = ["trajectory_id", "instance_id", "repo", "resolved"]
    for path in paths:
        harness, model = path.parts[-4:-2]
        for row in pq.read_table(path, columns=columns).to_pylist():
            if row["resolved"] not in (0, 1):
                continue
            tid = row["trajectory_id"]
            if tid in seen:
                raise ValueError(f"Duplicate trajectory ID {tid}")
            seen.add(tid)
            trials.append(Trial(tid, row["instance_id"], row["repo"].lower(), MODELS[model], harness, row["resolved"]))
    return sorted(trials, key=lambda t: t.tid)


def tool_definition(raw: str) -> dict:
    tool = json.loads(raw)
    if "input_schema" in tool:
        # Claude Code stores the Anthropic tool schema.
        tool["parameters"] = tool.pop("input_schema")
        tool = {"type": "function", "function": tool}
    if not tool["function"]["name"] or not isinstance(tool["function"]["parameters"], dict):
        raise ValueError("Invalid tool definition")
    return tool


def steps(messages: list[dict]) -> list[dict]:
    """Restore ATIF observations. NVIDIA records results in order without tool_call_id."""
    out = []
    pending = []
    for i, m in enumerate(messages, 1):
        role = m["role"]
        text = m["content"] or ""
        if role == "tool":
            if not pending:
                raise ValueError("Tool result without a preceding call")
            call_id = m.get("tool_call_id") or pending[0]
            pending.remove(call_id)
            out[-1].setdefault("observation", {"results": []})["results"].append(
                {"source_call_id": call_id, "content": text}
            )
            continue
        if pending:
            raise ValueError("Missing intermediate tool result")
        source = {"system": "system", "user": "user", "assistant": "agent"}[role]
        step = {"step_id": len(out) + 1, "source": source, "message": text}
        if role == "assistant":
            if m.get("reasoning_content"):
                step["reasoning_content"] = m["reasoning_content"]
            for j, call in enumerate(m.get("tool_calls") or []):
                fn = call["function"]
                args = json.loads(fn["arguments"])
                if not isinstance(args, dict) or not fn["name"]:
                    raise ValueError("Invalid tool call")
                call_id = call.get("id") or f"call_{i}_{j}"
                pending.append(call_id)
                step.setdefault("tool_calls", []).append(
                    {"tool_call_id": call_id, "function_name": fn["name"], "arguments": args}
                )
        out.append(step)
    # The final assistant action can end the episode without a tool response.
    if not any(s["source"] == "agent" for s in out):
        raise ValueError("No assistant turns")
    return out


def write_trial(directory: Path, t: Trial, messages: list[dict], tools: list[str]) -> None:
    agent = {"name": t.harness, "version": "unknown"}
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": t.tid,
        "agent": {**agent, "model_name": t.actor, "tool_definitions": [tool_definition(x) for x in tools or []]},
        "steps": steps(messages),
    }
    result = {
        "source": DATASET,
        "trajectory_id": t.tid,
        "task_name": t.issue,
        "repo": t.repo,
        "trial_name": directory.name,
        "agent_info": {**agent, "model_info": {"name": t.actor}},
        "verifier_result": {"rewards": {"reward": float(t.reward)}},
    }
    (directory / "agent").mkdir(parents=True)
    (directory / "agent/trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False))
    (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False))


def summary(rows: list[Trial]) -> dict:
    return {
        "trials": len(rows),
        "successes": sum(t.reward for t in rows),
        "issues": len({t.issue for t in rows}),
        "repos": len({t.repo for t in rows}),
        "actors": dict(Counter(t.actor for t in rows)),
        "harnesses": dict(Counter(t.harness for t in rows)),
    }


def convert(paths, root, splits):
    selected = {t.tid: (name, t) for name, rows in splits.items() for t in rows}
    if len(selected) != sum(map(len, splits.values())):
        raise ValueError("A trajectory was selected twice")

    def convert_file(path):
        columns = ["trajectory_id", "messages", "tools"]
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32):
            # Materialize only selected conversations as Python objects.
            keep = [tid in selected for tid in batch.column("trajectory_id").to_pylist()]
            for row in batch.filter(keep).to_pylist():
                tid = row["trajectory_id"]
                name, t = selected.pop(tid)
                directory = root / name / hashlib.sha256(tid.encode()).hexdigest()
                try:
                    write_trial(directory, t, row["messages"], row["tools"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{tid} in {path}: {exc}") from exc

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(convert_file, paths), 1):
            if i % 10 == 0:
                print(f"Converted {i}/{len(paths)} shards", flush=True)
    if selected:
        raise ValueError(f"Missing {len(selected)} trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", type=Path, help="Local dataset snapshot containing data/")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new output directory.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = args.source or Path(
        snapshot_download(
            DATASET, repo_type="dataset", allow_patterns=[f"data/*/{m}/swe-rebench-v2/*.parquet" for m in MODELS]
        )
    )
    paths = sorted(p for p in source.glob("data/*/*/swe-rebench-v2/*.parquet") if p.parts[-3] in MODELS)
    if not paths:
        parser.error(f"No SWE-rebench-v2 shards found under {source}")
    trials = index(paths)
    splits = split_trials(trials)
    manifest = {"dataset": DATASET, "seed": SEED, "eligible": len(trials), "unseen": UNSEEN}
    for name, part in splits.items():
        manifest[name] = summary(part)
    print(json.dumps(manifest, indent=2), flush=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".open-swe-") as tmp:
        root = Path(tmp)
        convert(paths, root, splits)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(args.out)
    print(f"Ready in {args.out}")


if __name__ == "__main__":
    main()
