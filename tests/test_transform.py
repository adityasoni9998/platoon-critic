"""The PPO transform credits a step's whole batch: it returns copies of the tagged rows with their advantages and
without the tags, leaving the originals as they were; whitens over the batch; starts the critic's training round, which
the hook awaits; gives 0 during the critic's warmup; passes untagged rows (an unscored agent's among them) unchanged;
and refuses a step of several microbatches."""

from types import SimpleNamespace

import pytest
from helpers import FakeCritic, agent, config, group, sample, step_context

from platoon_critic.config import TagsOptions
from platoon_critic.hook import PPOHook
from platoon_critic.tags import TAG_KEYS, Tags
from platoon_critic.transform import PPOTransform


def hook(**options):
    h = PPOHook(config(**options), "base")
    h.critic = FakeCritic()
    return h


async def batch(rewards):
    rows = [sample([0, 1, 1, 0, 1], [(f"c{i}a", 1, 3), (f"c{i}b", 4, 5)]) for i in range(len(rewards))]
    agents = [agent([row], reward=r) for row, r in zip(rows, rewards)]
    await Tags(SimpleNamespace(), TagsOptions()).assign(group(*agents))
    return [row.datum for row in rows]


def advantages(row):
    return row.loss_fn_inputs["advantages"].to_numpy()


async def test_the_batch_is_credited_and_whitened_over_the_batch_and_the_critic_round_is_awaited_at_drain():
    h = hook(whitening="turn")
    datums = await batch([1.0, 3.0])
    out = PPOTransform(h)(datums, step_context(step=0))
    assert all(not set(TAG_KEYS) & set(row.loss_fn_inputs) for row in out)  # tags stripped from what is sent
    assert all(set(TAG_KEYS) <= set(row.loss_fn_inputs) for row in datums)  # the originals keep theirs
    low, high = advantages(out[0]), advantages(out[1])
    assert low[0] == low[3] == 0.0  # positions that are not actions
    assert low[[1, 2, 4]].mean() < 0 < high[[1, 2, 4]].mean()  # whitened over the batch
    await h.drain(SimpleNamespace())
    end_metrics = []
    assert h.critic.trained_rows == [2]
    end = SimpleNamespace(kind="step", tracker=SimpleNamespace(scalar=lambda **kw: end_metrics.append(kw)))
    await h.published(end)
    [logged] = end_metrics
    assert logged["ppo/warmup"] == 0.0 and logged["ppo/trajectories"] == 2.0 and "ppo/critic_value_loss" in logged


async def test_warmup_steps_give_zero_advantages_but_train_the_critic():
    h = hook(warmup_steps=1)
    out = PPOTransform(h)(await batch([1.0, 0.0]), step_context(step=0))
    assert all(not advantages(row).any() for row in out)
    await h.drain(SimpleNamespace())
    assert h.critic.trained_rows == [2]


async def test_an_unscored_agent_s_rows_train_nothing_and_untagged_rows_pass_unchanged():
    h = hook(whitening="none")
    scored, unscored = await batch([1.0]), sample([0, 1], [("u", 1, 2)])
    await Tags(SimpleNamespace(), TagsOptions()).assign(group(agent([unscored], reward=None)))
    untagged = sample([0, 1]).datum
    out = PPOTransform(h)([*scored, unscored.datum, untagged], step_context())
    assert advantages(out[0]).any() and not advantages(out[1]).any()
    assert out[1] is unscored.datum and out[2] is untagged
    await h.drain(SimpleNamespace())


def test_a_step_of_several_microbatches_is_refused():
    with pytest.raises(RuntimeError, match="num_microbatches"):
        PPOTransform(hook())([], step_context(microbatch=1))


def test_a_batch_without_tags_passes_unchanged():
    rows = [sample([0, 1]).datum]
    assert PPOTransform(hook())(rows, step_context()) is rows


async def test_without_a_connected_critic_the_transform_fails_the_step():
    h = PPOHook(config(), "base")
    with pytest.raises(RuntimeError, match="not connected"):
        PPOTransform(h)(await batch([1.0]), step_context())
