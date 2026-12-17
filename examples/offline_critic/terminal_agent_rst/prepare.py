"""Prepare Recursive Task Synthesis archives for platoon-critic train."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import random
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = "Zhongzhi1228/Recursive-Task-Synthesis-Trajectories"
DEFAULT_OUT = Path("/tmp/platoon-critic/rst")
UNSEEN = "gpt-oss-120b"
ACTORS = (UNSEEN, "Qwen3.5-27B", "Qwen3.6-27B-base", "qwen35-27b-iter0000161-hf")


@dataclass(frozen=True)
class Trial:
    trajectory_id: str
    task_group_id: str
    reward: float
    shard: str


def eligible_trials(metadata: Path, max_shards: int | None) -> list[Trial]:
    """Keep completed binary-reward trajectories without recorded exceptions."""

    columns = ["trajectory_id", "task_group_id", "reward", "shard", "has_trajectory", "has_exception"]
    table = pq.read_table(metadata, columns=columns)
    shards = set(sorted(table["shard"].unique().to_pylist())[:max_shards])
    trials = []
    skipped = Counter()
    seen = set()
    for batch in table.to_batches():
        for row in batch.to_pylist():
            if row["shard"] not in shards:
                continue
            if not row["has_trajectory"]:
                skipped["missing trajectory"] += 1
            elif row["reward"] not in (0, 1):
                skipped["missing or invalid reward"] += 1
            elif row["has_exception"]:
                skipped["exception"] += 1
            else:
                trial = Trial(row["trajectory_id"], row["task_group_id"], row["reward"], row["shard"])
                if not re.fullmatch(r"rts_traj_[a-zA-Z0-9_-]+", trial.trajectory_id) or trial.trajectory_id in seen:
                    raise ValueError(f"Invalid or duplicate trajectory ID: {trial.trajectory_id}")
                seen.add(trial.trajectory_id)
                trials.append(trial)
    print(f"Skipped: {dict(skipped)}")
    return trials


def read_actors(path: Path, ids: set[str]) -> dict[str, str]:
    """Read actors from results and omit continuations the offline reader would skip."""
    actors = {}
    continued = set()
    with tarfile.open(path, mode="r|", bufsize=1024 * 1024) as archive:
        for member in archive:
            if not member.name.endswith(("/trajectory.json", "/result.json")):
                continue
            prefix, _, name = member.name.rpartition("/")
            tid = prefix.removeprefix("trajectories/")
            if tid not in ids or prefix != f"trajectories/{tid}":
                continue
            if not member.isfile():
                raise ValueError(f"Expected a regular file in {path}: {member.name}")
            if name == "trajectory.json":
                if json.load(archive.extractfile(member)).get("continued_trajectory_ref"):
                    continued.add(tid)
                continue
            if tid in actors:
                raise ValueError(f"Unexpected or duplicate result in {path}: {tid}")
            result = json.load(archive.extractfile(member))
            if result["trajectory_id"] != tid:
                raise ValueError(f"Wrong trajectory ID in {member.name}")
            actors[tid] = result["agent_info"]["model_info"]["name"]
    if actors.keys() != ids:
        raise ValueError(f"Missing results in {path}: {len(ids - actors.keys())}")
    for tid in continued:
        del actors[tid]
    return actors


def task_split(trials: list[Trial], val_fraction: float, val_size: int):
    """Task-only split for small pilots that do not contain all four actors."""
    train, held_out = [], []
    for trial in trials:
        digest = hashlib.sha256(trial.task_group_id.encode()).digest()
        split = held_out if int.from_bytes(digest[:8]) / 2**64 < val_fraction else train
        split.append(trial)

    if not train or not held_out:
        raise ValueError("Empty train or validation split. Check --val-fraction and --max-shards.")
    if len(held_out) > val_size:
        rng = random.Random(42)
        successes = [t for t in held_out if t.reward == 1]
        failures = [t for t in held_out if t.reward == 0]
        count = round(val_size * len(successes) / len(held_out))
        held_out = rng.sample(successes, count) + rng.sample(failures, val_size - count)
    return {"rst-train": train, "rst-val": held_out}


def actor_split(trials: list[Trial], actors: dict[str, str], val_size: int):
    """Take one rollout per actor and task group, preferring groups covered by the most actors."""
    groups = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        groups[trial.task_group_id][actors[trial.trajectory_id]].append(trial)
    if set(actors.values()) != set(ACTORS):
        raise ValueError(f"Expected four RST actors, got {Counter(actors.values())}. Use --val-fraction for pilots.")
    rng = random.Random(42)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda group: len(groups[group]), reverse=True)
    val = []
    for actor in ACTORS:
        available = [group for group in order if actor in groups[group]]
        if len(available) < val_size // len(ACTORS):
            raise ValueError(f"Too few distinct validation tasks for {actor}")
        for group in available[: val_size // len(ACTORS)]:
            val.append(rng.choice(groups[group][actor]))
    held_out = {t.task_group_id for t in val}
    train = [t for t in trials if actors[t.trajectory_id] != UNSEEN and t.task_group_id not in held_out]
    if {actors[t.trajectory_id] for t in train} != set(ACTORS) - {UNSEEN}:
        raise ValueError("Expected three training actors after holding out validation tasks")
    return {"rst-train": train, "rst-val": val}


def write_shard(path: Path, selected: dict[str, tuple[Trial, Path]]) -> None:
    """Copy only the two regular files needed per selected trial, in any archive order."""

    pending = {(tid, name) for tid in selected for name in ("trajectory.json", "result.json")}
    with tarfile.open(path, mode="r|", bufsize=1024 * 1024) as archive:
        for member in archive:
            prefix, _, name = member.name.rpartition("/")
            tid = prefix.removeprefix("trajectories/")
            if prefix != f"trajectories/{tid}" or tid not in selected or name not in ("trajectory.json", "result.json"):
                continue
            if not member.isfile() or (tid, name) not in pending:
                raise ValueError(f"Unexpected or duplicate file in {path}: {member.name}")
            pending.remove((tid, name))
            trial, directory = selected[tid]
            data = archive.extractfile(member).read()
            if name == "trajectory.json":
                # The agent already speaks ATIF. Its JSON commands are assistant text.
                (directory / "agent").mkdir(parents=True)
                (directory / "agent" / name).write_bytes(data)
            else:
                result = json.loads(data)
                if (
                    result["trajectory_id"] != tid
                    or result["task_group_id"] != trial.task_group_id
                    or result["verifier_result"]["rewards"]["reward"] != trial.reward
                    or result.get("exception_info") is not None
                ):
                    raise ValueError(f"Result disagrees with metadata for {tid}")
                result["task_name"] = trial.task_group_id
                directory.mkdir(parents=True, exist_ok=True)
                (directory / name).write_text(json.dumps(result, ensure_ascii=False))
    if pending:
        raise ValueError(f"{path} missing {len(pending)} files, including {min(pending)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="new directory for both splits (default: %(default)s)"
    )
    parser.add_argument("--source", type=Path, help="local dataset snapshot containing metadata/ and data/")
    parser.add_argument("--max-shards", type=int, help="use only the first N archives for a smaller run")
    parser.add_argument("--val-fraction", type=float, help="use a task-only holdout of this fraction for a pilot")
    parser.add_argument("--val-size", type=int, default=500, help="validation trials across all actors")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (args.val_fraction is not None and not 0 < args.val_fraction < 1) or args.val_size < 1 or args.workers < 1:
        parser.error("use 0 < --val-fraction < 1 and positive --val-size and --workers")
    if args.val_fraction is None and args.val_size % len(ACTORS):
        parser.error("--val-size must be divisible by four for equal actor counts")
    if args.max_shards is not None and args.max_shards < 1:
        parser.error("--max-shards must be positive")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new output directory.")

    def fetch(name: str) -> Path:
        if args.source:
            return args.source / name
        return Path(hf_hub_download(DATASET, name, repo_type="dataset"))

    trials = eligible_trials(fetch("metadata/trajectories.parquet"), args.max_shards)
    ids = defaultdict(set)
    for trial in trials:
        if not re.fullmatch(r"data/trajectories-\d+\.tar", trial.shard):
            raise ValueError(f"Unexpected archive path: {trial.shard}")
        ids[trial.shard].add(trial.trajectory_id)
    with ThreadPoolExecutor(args.workers) as pool:
        paths = dict(zip(ids, pool.map(fetch, ids), strict=True))
    if args.val_fraction is None:
        actors = {}
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for part in pool.map(read_actors, paths.values(), ids.values()):
                actors.update(part)
        print(f"Skipped continuations: {len(trials) - len(actors)}")
        trials = [t for t in trials if t.trajectory_id in actors]
        print(f"Eligible by actor: {Counter(actors.values())}")
        splits = actor_split(trials, actors, args.val_size)
    else:
        splits = task_split(trials, args.val_fraction, args.val_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".rst-") as temp:
        by_shard = defaultdict(dict)
        summary = {"dataset": DATASET, "unseen_actor": UNSEEN if args.val_fraction is None else None}
        for split, trials in splits.items():
            summary[split] = {
                "trials": len(trials),
                "task_groups": len({t.task_group_id for t in trials}),
                "successes": int(sum(t.reward for t in trials)),
            }
            if args.val_fraction is None:
                summary[split]["actors"] = dict(Counter(actors[t.trajectory_id] for t in trials))
            print(f"{split}: {summary[split]}", flush=True)
            for trial in trials:
                by_shard[trial.shard][trial.trajectory_id] = (trial, Path(temp) / split / trial.trajectory_id)

        def convert(shard: str) -> None:
            write_shard(paths[shard], by_shard[shard])
            print(f"Prepared {shard}", flush=True)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(convert, sorted(by_shard)))
        (Path(temp) / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        Path(temp).rename(args.out)
    print(f"Ready in {args.out}")


if __name__ == "__main__":
    main()
