"""Prepare matched SWE-bench Verified TRM panels. Run with PYTHONPATH=examples."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from offline_critic.swe_smith.privileged import format_info, locations
from offline_critic.swe_verified_trm.privileged import DEFAULT_OUT

SEED = 42
TRM = "tarsur385/swev-trm-trajectories-25models"
PARQUET = "data/test-00000-of-00001.parquet"
FILES = {
    "train.json": (TRM, "swev_trm_train_full32_norm.json"),
    "val.json": (TRM, "swev_trm_val_full32_norm.json"),
    "locations.parquet": ("adityasoni17/SWE-bench_Verified-code-search", PARQUET),
    "tasks.parquet": ("SWE-bench/SWE-bench_Verified", PARQUET),
}
# Public model release dates. Effort presets share the underlying model's date.
RELEASE = {
    "claude-4-opus": "2025-05-22",
    "claude-4-sonnet": "2025-05-22",
    "claude-4.5-haiku-high": "2025-10-15",
    "claude-4.5-opus-high": "2025-11-24",
    "claude-opus-4.6": "2026-02-05",
    "deepseek-v3.2-reasoner": "2025-12-01",
    "gemini-2.5-pro": "2025-06-17",
    "gemini-3-flash-high": "2025-12-17",
    "glm-4.6": "2025-09-30",
    "glm-5-high": "2026-02-12",
    "gpt-5-mini": "2025-08-07",
    "gpt-5.1-codex-medium": "2025-11-13",
    "gpt-5.1-medium": "2025-11-13",
    "gpt-5.2-1211": "2025-12-11",
    "gpt-oss-120b": "2025-08-05",
    "kimi-k2-instruct": "2025-07-11",
    "kimi-k2-thinking": "2025-11-06",
    "minimax-m2": "2025-10-27",
    "minimax-m2.5-high": "2026-02-12",
    "o3": "2025-04-16",
    "o4-mini": "2025-04-16",
    "qwen2.5-coder-32b-instruct": "2024-11-12",
    "qwen3-coder-480b-a35b-instruct": "2025-07-22",
}
EXCLUDED = {"gpt-5.2-codex", "gpt-5.2-high"}
SEEN = {"claude-4-opus", "gpt-5.1-medium"}
UNSEEN = {"qwen3-coder-480b-a35b-instruct", "kimi-k2-thinking", "minimax-m2"}


def references(files: dict[str, Path]) -> dict[str, str]:
    search = {x["instance_id"]: x for x in pq.read_table(files["locations.parquet"]).to_pylist()}
    result = {}
    for task in pq.read_table(files["tasks.parquet"]).to_pylist():
        issue = task["instance_id"]
        row = search[issue]
        if any(row[k] != task[k] for k in ("base_commit", "patch")):
            raise ValueError(f"Reference mismatch for {issue}")
        # Verified supplies a fix in the forward direction.
        result[issue] = format_info(
            task["patch"], locations(row["file_changes"]), task["FAIL_TO_PASS"], task["PASS_TO_PASS"]
        )
    return result


def write_trial(path: Path, row: dict) -> None:
    actor, issue = row["model"], row["task_id"]
    agent = {"name": row["agent_name"], "version": "unknown"}
    roles = {"assistant": "agent", "user": "user", "system": "system"}
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": row["trajectory_id"],
        "agent": {**agent, "model_name": actor},
        "steps": [
            {"step_id": i, "source": roles[m["role"]], "message": m["content"]}
            for i, m in enumerate(row["messages"], 1)
        ],
    }
    result = {
        "task_name": f"{issue}|{actor}",
        "verifier_result": {"rewards": {"reward": row["reward"]}},
        "agent_info": {**agent, "model_info": {"name": actor}},
    }
    (path / "agent").mkdir(parents=True)
    (path / "agent/trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False))
    (path / "result.json").write_text(json.dumps(result))


def prepare(out: Path, files: dict[str, Path]):
    issues = references(files)
    models = {m: dict(release_date=date, resolved=0, trials=0) for m, date in RELEASE.items()}
    pools = {}
    invalid = Counter()
    for split in ("train", "val"):
        pool = defaultdict(dict)
        pools[split] = pool
        for row in json.loads(files[f"{split}.json"].read_bytes()):
            actor, issue = row["model"], row["task_id"]
            if actor in EXCLUDED:
                continue
            if row["reward"] not in (0, 1) or actor in pool[issue]:
                raise ValueError(row["trajectory_id"])
            # Average over all labeled records, including validation and incomplete prompts.
            models[actor]["trials"] += 1
            models[actor]["resolved"] += int(row["reward"])
            messages = row["messages"]
            if [m["role"] for m in messages[:2]] != ["system", "user"] or not messages[1]["content"].startswith(
                "<pr_description>"
            ):
                invalid[split] += 1
                continue
            if not any(m["role"] == "assistant" and m["content"] for m in messages):
                raise ValueError(row["trajectory_id"])
            pool[issue][actor] = row
    train, val = pools["train"], pools["val"]
    if train.keys() & val.keys() or train.keys() | val.keys() != issues.keys():
        raise ValueError("Expected disjoint original splits covering all issues")
    matched = sorted(k for k in val if (SEEN | UNSEEN) <= val[k].keys())
    eligible = sorted(k for k in train if (SEEN | UNSEEN) <= train[k].keys())
    seen_tasks = set(random.Random(SEED).sample(eligible, len(matched)))
    panels = defaultdict(list)
    for issue, rows in train.items():
        for actor, row in rows.items():
            if actor not in UNSEEN and not (issue in seen_tasks and actor in SEEN):
                panels["train"].append(row)
    for task_kind, pool, tasks in [("seen", train, sorted(seen_tasks)), ("unseen", val, matched)]:
        for policy_kind, actors in [("seen", SEEN), ("unseen", UNSEEN)]:
            name = f"val-{policy_kind}-policy-{task_kind}-task"
            panels[name] = [pool[t][m] for t in tasks for m in sorted(actors)]
    manifest = dict(files=FILES, seed=SEED, missing_prompts=invalid, held_out_models=sorted(UNSEEN))
    hashes = set()
    for split, rows in panels.items():
        for row in rows:
            digest = hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate transcript {row['trajectory_id']}")
            hashes.add(digest)
            write_trial(out / split / digest, row)
        manifest[split] = dict(
            trials=len(rows),
            issues=len({r["task_id"] for r in rows}),
            actors=Counter(r["model"] for r in rows),
            resolved=int(sum(r["reward"] for r in rows)),
        )
        print(split, manifest[split], flush=True)
    (out / "privileged.json").write_text(json.dumps(dict(issues=issues, models=models), ensure_ascii=False))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="new directory for splits and privileged.json")
    parser.add_argument("--source", type=Path, help="local directory containing " + ", ".join(FILES))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new output directory.")
    files = {
        name: args.source / name if args.source else Path(hf_hub_download(repo, filename, repo_type="dataset"))
        for name, (repo, filename) in FILES.items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp) / args.out.name
        prepare(path, files)
        path.rename(args.out)
    print(f"Ready in {args.out}")


if __name__ == "__main__":
    main()
