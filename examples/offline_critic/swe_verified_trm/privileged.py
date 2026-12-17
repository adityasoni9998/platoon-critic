"""Critic-only reference text, indexed by the issue and the actor that attempted it."""

import json
import os
from functools import cache
from pathlib import Path

DEFAULT_OUT = Path("/tmp/platoon-critic/swe-verified-trm")


@cache
def references():
    path = Path(os.environ.get("SWE_VERIFIED_TRM_PRIVILEGED_INFO", DEFAULT_OUT / "privileged.json"))
    return json.loads(path.read_text())


def full_info(task_id: str) -> str:
    issue, actor = task_id.split("|")
    data = references()
    model = data["models"][actor]
    return (
        f"Agent model: {actor}\n"
        f"Model release date: {model['release_date']}\n"
        f"Avg. resolve rate on this dataset/task domain: {model['resolved'] / model['trials']:.2%}\n\n"
        + data["issues"][issue]
    )
