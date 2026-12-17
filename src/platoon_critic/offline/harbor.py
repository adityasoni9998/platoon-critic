"""The rollouts offline training reads (:func:`find_rollouts`), as Harbor writes a job's trials: a directory each, with
its ``result.json``, whose ``verifier_result.rewards[reward_key]`` is its reward, and its ``agent/trajectory.json``
(ATIF).  A rollout without a valid reward or a trajectory is left out, and counted by the reason.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rollout:
    """One rollout: its directory, the task it attempted, and its reward."""

    path: Path
    task: str
    reward: float


def find_rollouts(paths: list[str], reward_key: str = "reward") -> tuple[list[Rollout], Counter[str]]:
    """The rollouts in ``paths``, each a directory of rollouts, in a fixed order; and how many were left out for each
    reason.  A ``ValueError`` for a path that holds no rollout to train on."""

    rollouts: list[Rollout] = []
    skipped: Counter[str] = Counter()
    with ThreadPoolExecutor(64) as pool:  # a shared file system answers each read slowly
        for root in paths:
            directories = sorted(path.parent for path in Path(root).glob("*/result.json"))
            read = list(pool.map(lambda path: _read(path, reward_key), directories))
            found = [each for each in read if isinstance(each, Rollout)]
            if not found:
                raise ValueError(f"{root}: holds no rollout to train on")
            rollouts += found
            skipped.update(each for each in read if isinstance(each, str))
    return rollouts, skipped


def _read(path: Path, reward_key: str) -> Rollout | str:
    """The rollout at ``path``, or the reason it is left out."""

    result = json.loads((path / "result.json").read_text())
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get(reward_key)
    if reward is None or not math.isfinite(reward):
        return f"no reward named {reward_key}"
    if result.get("reward_valid") is False:  # the model's API or the sandbox failed, say
        return "a reward marked invalid"
    if not (path / "agent" / "trajectory.json").exists():
        return "no trajectory"
    return Rollout(path, str(result["task_name"]), float(reward))
