"""Writes nebius/SWE-rebench-openhands-trajectories as directories of rollouts, ``<out>/nebius-train`` and
``<out>/nebius-val``: a directory per rollout, with the ``result.json`` and the ``agent/trajectory.json`` (ATIF) that
offline critic training reads.  The validation rollouts are those of whole repositories, so that no issue of a
repository is both trained and validated on.

    uv run python examples/offline_critic/nebius/prepare.py [--limit 2000]

A rollout's reward is the row's ``resolved``.  A rollout that ran out of iterations, or got stuck, is a failure or a
success as its patch was judged; one that a failed model call or an unexpected error ended is marked
``reward_valid: false``, since its outcome is not the agent's.  ``--limit`` takes whole issues, in the order of the
hash that also picks the validation repositories, so a smaller conversion keeps several attempts at each issue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

DATASET = "nebius/SWE-rebench-openhands-trajectories"
FILE = "trajectories.parquet"
MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct"
# How an exit status starts when the rollout's end was the agent's own.
AGENT_ENDS = ("submit", "RuntimeError: Agent reached maximum iteration", "AgentStuckInLoopError")


def share(text: str) -> float:
    """A fixed number in [0, 1) for ``text``."""

    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8]) / 2**64


def without_nulls(value: Any) -> Any:
    """``value`` without its null entries: the dataset's columns give every tool the parameters of all of them."""

    if isinstance(value, dict):
        return {key: without_nulls(each) for key, each in value.items() if each is not None}
    if isinstance(value, list):
        return [without_nulls(each) for each in value]
    return value


def steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ATIF steps of a chat: a tool's message is its call's result, in the step that called it."""

    out: list[dict[str, Any]] = []
    for message in messages:
        role, content = message["role"], message["content"] or ""
        if role == "tool":
            result = {"source_call_id": message["tool_call_id"], "content": content}
            out[-1].setdefault("observation", {"results": []})["results"].append(result)
            continue
        step: dict[str, Any] = {
            "step_id": len(out) + 1,
            "source": "agent" if role == "assistant" else role,
            "message": content,
        }
        if message["tool_calls"]:
            step["tool_calls"] = [
                {
                    "tool_call_id": call["id"],
                    "function_name": call["function"]["name"],
                    "arguments": json.loads(call["function"]["arguments"]),
                }
                for call in message["tool_calls"]
            ]
        out.append(step)
    return out


def write_rollout(row: dict[str, Any], out: Path, val_fraction: float) -> str:
    """Write one row as a rollout; the name of the directory it is in."""

    split = "nebius-val" if share(row["repo"]) < val_fraction else "nebius-train"
    identity = uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET}/{row['trajectory_id']}")
    rollout = out / split / f"{row['instance_id']}__{identity.hex[:8]}"
    agent = {"name": "openhands", "version": "0.54.0"}
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": row["trajectory_id"],
        "trajectory_id": row["trajectory_id"],
        "agent": {**agent, "model_name": MODEL, "tool_definitions": without_nulls(row["tools"])},
        "steps": steps(row["trajectory"]),
    }
    status = row["exit_status"] or "unknown"
    result: dict[str, Any] = {
        "id": str(identity),
        "task_name": row["instance_id"],
        "trial_name": rollout.name,
        "source": DATASET,
        "agent_info": {**agent, "model_info": {"name": MODEL}},
        "verifier_result": {"rewards": {"reward": float(row["resolved"])}},
        "reward_valid": status.startswith(AGENT_ENDS),
    }
    if status != "submit":
        result["exception_info"] = {"exception_type": status.split(":")[0], "exception_message": status}
    (rollout / "agent").mkdir(parents=True, exist_ok=True)
    (rollout / "agent" / "trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False))
    (rollout / "result.json").write_text(json.dumps(result))
    return split


def write_group(path: str, group: int, chosen: set[str] | None, out: Path, val_fraction: float) -> Counter[str]:
    """Write the rows of one row group of the dataset's file whose issue is in ``chosen`` (None: all of them)."""

    import pyarrow.parquet as pq

    written: Counter[str] = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, row_groups=[group]):
        for row in batch.to_pylist():
            if chosen is None or row["instance_id"] in chosen:
                written[write_rollout(row, out, val_fraction)] += 1
    return written


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out", type=Path, default=Path("/tmp/platoon-critic/nebius"), help="new directory for both splits"
    )
    parser.add_argument("--limit", type=int, help="stop after the issues that reach this many rollouts")
    parser.add_argument("--val-fraction", type=float, default=0.05, help="the share of repositories held out")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new output directory.")
    if not 0 < args.val_fraction < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use 0 < --val-fraction < 1 and positive --workers and --limit")
    path = hf_hub_download(DATASET, FILE, repo_type="dataset")
    chosen = None
    if args.limit:
        counts = Counter(pq.read_table(path, columns=["instance_id"])["instance_id"].to_pylist())
        chosen, total = set(), 0
        for issue in sorted(counts, key=share):
            if total >= args.limit:
                break
            chosen.add(issue)
            total += counts[issue]
    written: Counter[str] = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        groups = range(pq.ParquetFile(path).num_row_groups)
        for each in [pool.submit(write_group, path, g, chosen, args.out, args.val_fraction) for g in groups]:
            written += each.result()
    print(f"wrote {dict(written)} under {args.out}")


if __name__ == "__main__":
    main()
