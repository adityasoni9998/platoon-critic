"""``credit: platoon_critic:Tags``: the credit estimator of an environment entry trained with PPO.  It computes no
advantage: it writes each row's place in its trajectory into the row, for the PPO transform to credit the step's batch
with (:mod:`platoon_critic.transform`).

PPO credits a step's whole batch at once, with a critic trained through the step before, and the batch is only known
inside the training step, which sees the rows as plain ``tinker.Datum``s.  What a datum does not say, and GAE needs, is
known here, as each group settles (``TrainingSample``, with ``needs_agents``): which trajectory a row belongs to, its
place among that trajectory's rows (a trajectory trains as several rows when a prefix break or a context compaction
starts a new training sequence), the token spans of the model calls it trains, and the reward of each call.  ``assign``
writes them into each row's ``loss_fn_inputs`` under the keys of :data:`TAG_KEYS`, which travel with the row through
platoon's filters, its queue of settled groups and its checkpoints, and which the transform reads and removes before
the row is sent to the policy's service.

Rewards: under ``reward_mode: terminal`` an agent's processed reward goes on its last call; under ``turn``, each reward
its spans name (``AgentRun.spans``) goes on the span's last call, a span with no reward adding nothing, and an agent
that names no spans falls back to its processed reward.  The rows keep the advantages the converter loaded (each
action token its trajectory's processed reward) until the transform replaces them.

An unscored agent (its reward None) has no rows in platoon 0.7.1, whose converter leaves out an interrupted
trajectory's and an unjudged child's; should one have rows, ``assign`` sets their advantages to 0 and leaves them
untagged, so that they train on nothing and the transform passes them by.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import platoon.experimental as px
import tinker
from tinker import TensorData

from platoon_critic.config import TagsOptions, parse_tags_options

# The row's trajectory, as a 63-bit number of its id (int64, [1]).
TRAJECTORY = "_ppo_trajectory"
# The row's place among its trajectory's rows, in the order of its model calls (int64, [1]).
ROW = "_ppo_row"
# The token spans of the model calls the row trains, in target coordinates: start and end of each, in order
# (int64, [2 * calls]).
CALLS = "_ppo_calls"
# The reward of each of those calls (float32, [calls]).
REWARDS = "_ppo_rewards"
TAG_KEYS = (TRAJECTORY, ROW, CALLS, REWARDS)


def trajectory_number(trajectory_id: str) -> int:
    """The low 63 bits of ``trajectory_id``, a UUID as platoon mints it, which a row's tag holds (a ``TensorData``
    holds no strings, and int64 no more bits)."""

    return uuid.UUID(trajectory_id).int & (2**63 - 1)


def is_tagged(datum: tinker.Datum) -> bool:
    """Whether ``datum`` carries the tags :class:`Tags` writes."""

    return TRAJECTORY in datum.loss_fn_inputs


class Tags(px.CreditEstimatorBase):
    """Tags each row with its place in its trajectory (the module's docstring)."""

    needs_agents = True  # each row's agent, trajectory and calls
    reads_spans = True  # turn rewards come in spans (reward_mode: turn)
    credits_single_members = True  # the critic is the baseline: a group of one trains
    options_schema = staticmethod(parse_tags_options)

    def __init__(self, setup: px.CreditSetup, options: TagsOptions | None = None) -> None:
        super().__init__(setup, options if options is not None else TagsOptions())

    @staticmethod
    def check(options: TagsOptions, ctx: px.CreditCheckContext) -> None:
        """The run attaches the PPO hook, which credits the rows this estimator tags: without it they would train on
        the advantages the converter loaded."""

        if not _names_ppo_hook(ctx.config):
            raise ValueError(
                "credit: platoon_critic:Tags tags rows for the PPO hook, which credits them: add "
                "trainer_options.hooks: [{hook: platoon_critic:PPOHook, options: {critic: {url: ...}}}]"
            )

    async def assign(self, group: px.CreditGroup) -> None:
        """Tag every row of ``group``'s agents (the module's docstring)."""

        for member in group.members:
            for agent in member.agents:
                if agent.samples:
                    self._tag_agent(agent)

    def _tag_agent(self, agent: px.AgentRun) -> None:
        """Tag one agent's rows: their trajectory, their order, their calls and each call's reward; or, for an
        unscored agent, set their advantages to 0 (the module's docstring)."""

        if agent.reward is None:
            for sample in agent.samples:
                inputs = sample.datum.loss_fn_inputs
                inputs["advantages"] = TensorData.from_numpy(np.zeros(len(inputs["target_tokens"].data), np.float32))
            return
        trajectory = trajectory_number(agent.trajectory_id)
        rows: list[list[tuple[int, int]]] = []
        rewards: list[list[float]] = []
        call_place: dict[str, tuple[int, int]] = {}  # a call's id: its row and its place among the row's calls
        for row, sample in enumerate(agent.samples):
            spans = []
            for call_id, start, end in sample.calls:
                if end <= start:
                    continue  # a call with no target token in this row
                call_place[call_id] = (row, len(spans))
                spans.append((start, end))
            rows.append(spans)
            rewards.append([0.0] * len(spans))
        self._place_rewards(agent, rows, rewards, call_place)
        for row, sample in enumerate(agent.samples):
            inputs = sample.datum.loss_fn_inputs
            inputs[TRAJECTORY] = TensorData.from_numpy(np.array([trajectory], dtype=np.int64))
            inputs[ROW] = TensorData.from_numpy(np.array([row], dtype=np.int64))
            inputs[CALLS] = TensorData.from_numpy(np.array(rows[row], dtype=np.int64).reshape(-1))
            inputs[REWARDS] = TensorData.from_numpy(np.array(rewards[row], dtype=np.float32))

    def _place_rewards(self, agent: px.AgentRun, rows, rewards, call_place) -> None:
        """Put the agent's rewards on its calls: its spans' on each span's last call under ``reward_mode: turn``, else
        (or when it names no spans) its processed reward on its last call."""

        if self.options.reward_mode == "turn" and agent.spans is not None:
            for span in agent.spans:
                if span.reward is None:
                    continue  # an unscored span adds nothing, not a reward of 0
                places = [call_place[call] for call in span.calls if call in call_place]
                if places:
                    row, index = max(places)  # the span's last call, in the agent's order
                    rewards[row][index] += float(span.reward)
            return
        for row in range(len(rows) - 1, -1, -1):
            if rows[row]:
                rewards[row][-1] += float(agent.reward)
                return


def _names_ppo_hook(config: Any) -> bool:
    """Whether ``config``'s ``trainer_options.hooks`` attach ``platoon_critic:PPOHook``, by any of the ways a config
    names a hook."""

    for item in config.trainer_options.get("hooks") or ():  # each pkg.mod:Hook, or {hook: pkg.mod:Hook, options}
        ref = str(item.get("hook") if isinstance(item, dict) else item)
        if "platoon_critic" in ref and "PPOHook" in ref:
            return True
    return False
