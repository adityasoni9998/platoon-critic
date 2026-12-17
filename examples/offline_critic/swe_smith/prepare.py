"""Prepare SWE-smith XML rollouts with a matched, issue-disjoint Claude 3.5 / GPT-4o holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

DATASET = "SWE-bench/SWE-smith-trajectories"
DEFAULT_OUT = Path("/tmp/platoon-critic/swe-smith-xml")
CLAUDE35 = "claude-3-5-sonnet-20241022"
CLAUDE37 = "claude-3-7-sonnet-20250219"
GPT4O = "gpt-4o-2024-08-06"
VAL_ACTORS = {"val-claude-3.5": CLAUDE35, "val-gpt-4o": GPT4O}
SEED = 42


@dataclass(frozen=True)
class Trial:
    issue: str
    actor: str
    resolved: bool
    prompt_hash: bytes
    messages_hash: bytes


def rows(path: Path):
    columns = ["traj_id", "instance_id", "model", "resolved", "messages"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=64):
        yield from batch.to_pylist()


def index(paths: list[Path]) -> dict[str, Trial]:
    """One entry per trajectory. Keep only fingerprints in memory between passes."""
    trials = {}
    for path in paths:
        for row in rows(path):
            tid, raw = row["traj_id"], row["messages"]
            if type(row["resolved"]) is not bool or row["model"] not in (CLAUDE35, CLAUDE37, GPT4O):
                raise ValueError(f"Unexpected reward or model for {tid}")
            messages = json.loads(raw)
            if [m["role"] for m in messages[:2]] != ["system", "user"]:
                raise ValueError(f"Missing prompt for {tid}")
            prompt = json.dumps(messages[:2], sort_keys=True).encode()
            trial = Trial(
                row["instance_id"],
                row["model"],
                row["resolved"],
                hashlib.sha256(prompt).digest(),
                hashlib.sha256(raw.encode()).digest(),
            )
            if trials.setdefault(tid, trial) != trial:
                raise ValueError(f"Conflicting copies of {tid}")
    return trials


def split_trials(trials: dict[str, Trial]) -> dict[str, str]:
    """Sample one pair per issue with identical initial messages, independently of reward and length."""
    prompts = defaultdict(lambda: defaultdict(list))
    for tid, t in trials.items():
        if t.actor in VAL_ACTORS.values():
            prompts[t.issue, t.prompt_hash][t.actor].append(tid)

    rng = random.Random(SEED)
    held_out = set()
    selected = {}
    for (issue, _), actors in sorted(prompts.items()):
        if issue in held_out or len(actors) != 2:
            continue
        held_out.add(issue)
        for split, actor in VAL_ACTORS.items():
            selected[rng.choice(sorted(actors[actor]))] = split
    for tid, t in trials.items():
        if t.actor != GPT4O and t.issue not in held_out:
            selected[tid] = "train"
    if not held_out or "train" not in selected.values():
        raise ValueError("Empty train or validation split")
    return selected


def write_rollout(directory: Path, row: dict) -> None:
    """Keep XML actions as assistant text and observations as user text, exactly as recorded."""
    tid, actor = row["traj_id"], row["model"]
    roles = {"system": "system", "user": "user", "assistant": "agent"}
    steps = [
        {"step_id": i, "source": roles[m["role"]], "message": m["content"]}
        for i, m in enumerate(json.loads(row["messages"]), 1)
    ]
    agent = {"name": "SWE-agent", "version": "unknown"}
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": tid,
        "agent": {**agent, "model_name": actor},
        "steps": steps,
    }
    result = {
        "task_name": row["instance_id"],
        "trial_name": directory.name,
        "trajectory_id": tid,
        "source": DATASET,
        "agent_info": {**agent, "model_info": {"name": actor}},
        "verifier_result": {"rewards": {"reward": float(row["resolved"])}},
    }
    (directory / "agent").mkdir(parents=True)
    (directory / "agent" / "trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False))
    (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="new directory for all splits")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new output directory.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns="data/xml-*.parquet"))
    paths = sorted(source.glob("data/xml-*.parquet"))
    trials = index(paths)
    selected = split_trials(trials)
    summary = {"revision": source.name, "seed": SEED, "unique_trajectories": len(trials)}
    for split in ("train", *VAL_ACTORS):
        part = [trials[tid] for tid, name in selected.items() if name == split]
        summary[split] = {
            "trials": len(part),
            "issues": len({t.issue for t in part}),
            "successes": sum(t.resolved for t in part),
            "actors": dict(Counter(t.actor for t in part)),
        }
    print(json.dumps(summary, indent=2), flush=True)

    with ThreadPoolExecutor(4) as pool:
        with TemporaryDirectory(dir=args.out.parent, prefix=".swe-smith-") as tmp:
            root = Path(tmp)

            def jobs():
                for path in paths:
                    for row in rows(path):
                        tid = row["traj_id"]
                        split = selected.pop(tid, None)
                        if split:
                            # A digest keeps arbitrary upstream IDs out of filesystem paths.
                            yield root / split / hashlib.sha256(tid.encode()).hexdigest(), row
                if selected:
                    raise ValueError(f"Missing {len(selected)} selected trajectories")

            # Bound the number of full conversations queued for writing.
            for batch in batched(jobs(), 128):
                directories, records = zip(*batch, strict=True)
                list(pool.map(write_rollout, directories, records))
            (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
            root.rename(args.out)
    print(f"Ready in {args.out}")


if __name__ == "__main__":
    main()
