"""Fakes the tests share: rows as real ``tinker.Datum``s, platoon's credit types (a group, its members, agents and
samples), a critic in place of the critic's server, and what the PPO hook reads of a run and of a step's end."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import numpy as np
import tinker
import torch
from tinker import TensorData

from platoon_critic.config import parse_config

# The critic's URL in the tests' options: never contacted, since FakeCritic stands in for the server.
CRITIC_URL = "http://critic"


def datum(mask) -> tinker.Datum:
    """A row with ``mask``'s target tokens, its action tokens loaded with an advantage of 1 (the converter's)."""

    mask = np.asarray(mask, dtype=np.float32)
    n = len(mask)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(range(n))),
        loss_fn_inputs={
            "target_tokens": TensorData.from_numpy(np.arange(n, dtype=np.int64)),
            "mask": TensorData.from_numpy(mask),
            "logprobs": TensorData.from_numpy(np.zeros(n, dtype=np.float32)),
            "advantages": TensorData.from_numpy(mask.copy()),
        },
    )


def sample(mask, calls=()) -> SimpleNamespace:
    """A ``TrainingSample``: a row of ``mask`` and the model ``calls`` it trains, each ``(call_id, start, end)``."""

    row = datum(mask)
    return SimpleNamespace(datum=row, mask=torch.tensor(mask, dtype=torch.float32), calls=tuple(calls))


def agent(samples, reward=1.0, spans=None, agent_id="a0") -> SimpleNamespace:
    """An ``AgentRun`` with its rows, its processed reward (None: unscored) and the spans it names, of a trajectory of
    its own (a new UUID, as platoon mints them)."""

    return SimpleNamespace(
        samples=list(samples),
        reward=reward,
        spans=spans,
        trajectory_id=str(uuid.uuid4()),
        agent_id=agent_id,
    )


def group(*agents, task_id="task") -> SimpleNamespace:
    """A ``CreditGroup`` with one member per agent."""

    members = [SimpleNamespace(index=index, agents=[a]) for index, a in enumerate(agents)]
    return SimpleNamespace(task_id=task_id, members=members, agents=lambda: list(agents))


def config(**overrides):
    """The PPO hook's options."""

    return parse_config({"critic": {"url": CRITIC_URL}, **overrides})


class FakeCritic:
    """A critic in place of the critic's server: every value ``value``, and training changes nothing; it records what
    was trained, saved and loaded."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value
        self.trained_rows: list[int] = []
        self.saved: list[str] = []
        self.loaded: list[str] = []

    async def forward(self, datums: list) -> list[np.ndarray]:
        return [
            np.full(len(d.loss_fn_inputs["target_tokens"].to_numpy()), self.value, dtype=np.float32) for d in datums
        ]

    async def train(self, rows: list) -> tuple[dict[str, float], list[np.ndarray]]:
        self.trained_rows.append(len(rows))
        values = [np.full(len(row.returns), self.value, dtype=np.float32) for row in rows]
        return {"value_loss": 0.0, "optimizer_steps": 0.0}, values

    async def save(self, name: str) -> str:
        path = f"critic/{name}"
        self.saved.append(path)
        return path

    async def load(self, path: str) -> None:
        self.loaded.append(path)

    async def load_weights(self, path: str) -> None:
        self.loaded.append(f"weights of {path}")


def run_config(**train) -> SimpleNamespace:
    """A training config as the hook reads it: the rl trainer, one entry credited by ``platoon_critic:Tags``."""

    settings = {
        "num_minibatches": 1,
        "num_microbatches": 1,
        "stale_filter": "group",
        "model_name": "base",
        "group_admission": "all",
    }
    settings.update(train)
    workflow = SimpleNamespace(rollout_isolation="process", filter_errors=False, subagent_datum_keep_probability=1.0)
    return SimpleNamespace(
        trainer="rl",
        train=SimpleNamespace(workflow_config=workflow, **settings),
        environments=[entry("platoon_critic:Tags")],
    )


def entry(credit: str | None) -> SimpleNamespace:
    """An environment entry as the hook reads it, credited by ``credit``."""

    return SimpleNamespace(credit=credit, label="env", workflow_config={}, workflow_kwargs={}, group_admission=None)


def step_context(step=0, minibatch=0, microbatch=0) -> SimpleNamespace:
    """A ``BatchTransformContext``."""

    return SimpleNamespace(train_step=step, minibatch_num=minibatch, microbatch_num=microbatch)


def step_end(kind="step", step=0) -> SimpleNamespace:
    """A ``StepEnd`` whose tracker records what the hook logs."""

    rows: list[dict] = []
    return SimpleNamespace(
        kind=kind, step=step, tracker=SimpleNamespace(scalar=lambda **kw: rows.append(kw), rows=rows)
    )
