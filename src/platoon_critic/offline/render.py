"""A conversation as the row of tokens the critic trains on, and a rollout's reward as its value targets.

:func:`render` turns a conversation into one row: its tokens, and where each turn (a model call, which the critic
values) starts and ends in them.  The row ends with the last turn.  The tokens come from the renderer's
``build_supervised_example``, as in supervised training, with the system prompt and the tools first, as platoon's model
gateway puts them online.

The critic should read the same tokens offline as online, where prompts come from the renderer's
``build_generation_prompt``.  So the two methods must give the same tokens for the same conversation; if they differ,
fix the renderer.  A renderer without ``build_supervised_example``, such as platoon's ``chat_template`` and its presets,
cannot be used.

:func:`build_critic_trajectory` turns a rendered rollout into what the critic trains on, with the rollout's reward on
its last turn.  Under lambda 1 the value targets need no value of the critic's, so it computes them: over the whole
trajectory, and only then cuts the row to ``max_tokens``, after the last turn that fits.  Under lambda below 1 they need
the critic's values, and :meth:`CriticTrajectory.set_values` computes them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import tinker
from numpy.typing import NDArray
from platoon.gateway.core import to_cookbook_messages, to_cookbook_tool_specs
from tinker import TensorData
from tinker_cookbook.renderers import Renderer, TrainOnWhat

from platoon_critic.config import PPOConfig
from platoon_critic.critic import CriticRow
from platoon_critic.gae import Turn, compute_gae
from platoon_critic.offline.atif import Conversation, Unreadable
from platoon_critic.offline.config import TrainCriticConfig
from platoon_critic.offline.harbor import Rollout


@dataclass
class CriticTrajectory:
    """A rollout ready to train on: its row; its turns in the row's target coordinates; and whether the row was
    cut, so that it lacks the trajectory's last turns.  Under lambda below 1 the row has no value positions, and so
    trains nothing, until :meth:`set_values`."""

    rollout: Rollout
    row: CriticRow
    turns: list[Turn]
    truncated: bool

    def set_values(self, values: NDArray[np.float32], config: TrainCriticConfig) -> None:
        """Set the critic's ``values`` of the row, as the values to clip around, and under lambda below 1, where no row
        is cut, compute its value targets from them."""

        row = self.row
        if config.ppo.critic_lambda < 1:
            row.returns, row.critic_mask = value_targets(self.turns, values, config.ppo)
        row.old_values = np.where(row.critic_mask, values, np.float32(0)).astype(np.float32)


def render(
    renderer: Renderer, conversation: Conversation, privileged_info: str | None = None
) -> tuple[NDArray[np.int32], list[Turn]]:
    """``conversation`` as one row (the module's docstring): its tokens, and its turns in target coordinates, where a
    token is one position earlier (the row's input is every token but the last)."""

    messages: list[Any] = [
        {**message, "trainable": valued}
        for message, valued in zip(to_cookbook_messages(conversation.messages), conversation.valued, strict=True)
    ]
    if privileged_info is not None:
        # Later user messages can be environment observations. Only augment the initial task.
        first = next((m for m in messages if m["role"] in ("user", "assistant")), None)
        if first is None or first["role"] != "user":
            raise ValueError("privileged_info requires a user prompt before the first assistant action")
        first["content"] += f"\n\n<privileged_information>\n{privileged_info}\n</privileged_information>"
    # The renderer writes the tools into the system prompt, as platoon's gateway does online.
    if conversation.tools:
        system = messages.pop(0)["content"] if messages[0]["role"] == "system" else ""
        tools: Any = to_cookbook_tool_specs(conversation.tools)
        prefix = renderer.create_conversation_prefix_with_tools(tools, system_prompt=system)
        messages = [{**message, "trainable": False} for message in prefix] + messages
    model_input, weights = renderer.build_supervised_example(messages, TrainOnWhat.CUSTOMIZED)

    # A turn is a run of weighted tokens: the next message's header, which has no weight, ends it.
    edges = np.flatnonzero(np.diff(weights.numpy() > 0, prepend=False, append=False))
    turns = [Turn(row=0, start=start - 1, end=end - 1) for start, end in edges.reshape(-1, 2).tolist()]
    if len(turns) != sum(conversation.valued):
        raise Unreadable("a turn rendered as no tokens of its own")
    return np.asarray(model_input.to_ints()[: turns[-1].end + 1], dtype=np.int32), turns


def value_targets(
    turns: list[Turn], values: NDArray[np.float32], config: PPOConfig
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """The value targets of a row that holds ``turns``, from the critic's ``values`` of it, and the mask of the
    positions they are at: those :func:`platoon_critic.gae.compute_batch` gives, without what only an actor needs."""

    token = config.value_granularity == "token"
    spans = [np.arange(turn.start, turn.end if token else turn.start + 1) for turn in turns]
    positions = np.concatenate(spans)
    # A turn's reward comes after its last action token, so it goes on the turn's last position.
    rewards = np.zeros(len(positions), dtype=np.float32)
    rewards[np.cumsum([len(span) for span in spans]) - 1] = [turn.reward for turn in turns]
    returns, mask = np.zeros(len(values), dtype=np.float32), np.zeros(len(values), dtype=np.bool_)
    _, returns[positions] = compute_gae(values[positions], rewards, config.gamma, config.critic_lambda)
    mask[positions] = True
    return returns, mask


def build_critic_trajectory(
    rollout: Rollout, tokens: NDArray[np.int32], turns: list[Turn], config: TrainCriticConfig
) -> CriticTrajectory | None:
    """``rollout``, rendered as ``tokens`` and ``turns``, ready to train on (the module's docstring); None for one
    longer than ``max_tokens`` that is dropped, or whose first turn does not fit."""

    turns = [*turns[:-1], replace(turns[-1], reward=rollout.reward)]
    kept = [turn for turn in turns if turn.end < config.critic_pretrain.max_tokens]
    if not kept or (len(kept) < len(turns) and config.critic_pretrain.overlong_trajectories == "drop"):
        return None
    size = kept[-1].end
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:size].tolist()),
        loss_fn_inputs={"target_tokens": TensorData.from_numpy(tokens[1 : size + 1].astype(np.int64))},
    )
    zeros = np.zeros(len(tokens) - 1, dtype=np.float32)
    if config.ppo.critic_lambda < 1:
        returns, mask = zeros, np.zeros(len(zeros), dtype=np.bool_)  # until set_values
    else:
        returns, mask = value_targets(turns, zeros, config.ppo)
    row = CriticRow(datum=datum, old_values=zeros[:size], returns=returns[:size], critic_mask=mask[:size])
    return CriticTrajectory(rollout, row, kept, truncated=len(kept) < len(turns))
