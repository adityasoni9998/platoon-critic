"""A step's batch becomes trajectories of turns from its rows' tags: a trajectory continues across its rows, in the
order its calls were made whatever order the batch holds them in; rows of different trajectories stay apart; untagged
rows take no part; and a turn without action tokens does not train."""

from types import SimpleNamespace

from helpers import agent, group, sample

from platoon_critic.config import TagsOptions
from platoon_critic.tags import Tags
from platoon_critic.trajectories import collect


async def tag(*agents, reward_mode="terminal"):
    await Tags(SimpleNamespace(), TagsOptions(reward_mode=reward_mode)).assign(group(*agents))


async def test_a_trajectory_continues_across_its_rows_in_call_order():
    first = sample([0, 1, 1, 0, 1], [("c0", 1, 3), ("c1", 4, 5)])
    second = sample([0, 1, 0, 1], [("c2", 1, 2), ("c3", 3, 4)])
    await tag(agent([first, second], reward=2.0))
    step = collect([second.datum, first.datum])  # the batch holds them out of order
    [turns] = step.trajectories
    assert step.rows == [1, 0]  # the first row first
    assert [(t.row, t.start, t.end) for t in turns] == [(0, 1, 3), (0, 4, 5), (1, 1, 2), (1, 3, 4)]
    assert [t.reward for t in turns] == [0.0, 0.0, 0.0, 2.0]


async def test_trajectories_stay_apart_and_untagged_rows_take_no_part():
    a, b = sample([0, 1], [("a0", 1, 2)]), sample([1, 1], [("b0", 0, 2)])
    await tag(agent([a], reward=1.0), agent([b], reward=0.0))
    untagged = sample([0, 1]).datum
    step = collect([a.datum, untagged, b.datum])
    assert len(step.trajectories) == 2 and sorted(step.rows) == [0, 2]


async def test_a_turn_without_action_tokens_does_not_train():
    row = sample([0, 0, 1], [("c0", 0, 2), ("c1", 2, 3)])  # c0's tokens are none of the mask's actions
    await tag(agent([row]))
    [turns] = collect([row.datum]).trajectories
    assert [t.train for t in turns] == [False, True]
