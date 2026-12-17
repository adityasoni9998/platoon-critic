"""``credit: platoon_critic:Tags`` tags each row with its place in its
trajectory: one trajectory over the rows a prefix break splits it into, in order; each call's token span; the terminal
reward on the agent's last call, or under ``reward_mode: turn`` each span's reward on its last call; and an unscored
agent's rows left untagged with advantages of 0.  It refuses a config without the PPO hook, and credits groups of
one rollout."""

from types import SimpleNamespace

import numpy as np
import pytest
from helpers import agent, group, sample
from platoon.experimental import Span
from platoon.train.credit.runtime import credits_single_members

from platoon_critic.config import TagsOptions
from platoon_critic.tags import CALLS, REWARDS, ROW, TRAJECTORY, Tags, is_tagged, trajectory_number


def tags(row):
    inputs = row.datum.loss_fn_inputs
    return {key: inputs[key].to_numpy().tolist() for key in (TRAJECTORY, ROW, CALLS, REWARDS)}


async def test_a_trajectory_split_by_a_prefix_break_is_tagged_in_order_with_its_calls():
    first = sample([0, 1, 1, 0, 1], [("c0", 1, 3), ("c1", 4, 5)])
    second = sample([0, 1, 0, 1], [("c2", 1, 2), ("c3", 3, 4)])  # a compaction's summary call c2, then c3
    run = agent([first, second], reward=2.0)
    await Tags(SimpleNamespace(), TagsOptions()).assign(group(run))
    a, b = tags(first), tags(second)
    assert a[TRAJECTORY] == b[TRAJECTORY] == [trajectory_number(run.trajectory_id)]
    assert (a[ROW], b[ROW]) == ([0], [1])
    assert (a[CALLS], b[CALLS]) == ([1, 3, 4, 5], [1, 2, 3, 4])
    assert (a[REWARDS], b[REWARDS]) == ([0.0, 0.0], [0.0, 2.0])  # the terminal reward on the last call


async def test_turn_rewards_go_on_each_span_s_last_call_and_unscored_spans_add_nothing():
    row = sample([1, 1, 0, 1, 1], [("c0", 0, 2), ("c1", 3, 4), ("c2", 4, 5)])
    spans = (Span(frozenset({"c0"}), 0.2), Span(frozenset({"c1", "c2"}), 1.0), Span(frozenset({"c0"}), None))
    estimator = Tags(SimpleNamespace(), TagsOptions(reward_mode="turn"))
    await estimator.assign(group(agent([row], reward=1.2, spans=spans)))
    assert tags(row)[REWARDS] == pytest.approx([0.2, 0.0, 1.0])


async def test_without_spans_turn_mode_falls_back_to_the_terminal_reward():
    row = sample([0, 1], [("c0", 1, 2)])
    await Tags(SimpleNamespace(), TagsOptions(reward_mode="turn")).assign(group(agent([row], reward=0.5)))
    assert tags(row)[REWARDS] == [0.5]


async def test_an_unscored_agent_s_rows_are_left_untagged_with_advantages_of_0():
    row = sample([0, 1, 1, 0, 1], [("c0", 1, 3), ("c1", 4, 5)])
    await Tags(SimpleNamespace(), TagsOptions()).assign(group(agent([row], reward=None)))
    assert not is_tagged(row.datum)
    assert not np.asarray(row.datum.loss_fn_inputs["advantages"].data).any()


def test_a_config_without_the_ppo_hook_is_refused():
    ctx = SimpleNamespace(config=SimpleNamespace(trainer_options={"hooks": []}))
    with pytest.raises(ValueError, match="PPOHook"):
        Tags.check(TagsOptions(), ctx)
    ok = SimpleNamespace(config=SimpleNamespace(trainer_options={"hooks": [{"hook": "platoon_critic:PPOHook"}]}))
    Tags.check(TagsOptions(), ok)


def test_an_entry_with_groups_of_one_is_credited():
    """platoon warns that an entry's groups of one train nothing, unless its estimator credits them."""

    assert credits_single_members("platoon_critic:Tags")
