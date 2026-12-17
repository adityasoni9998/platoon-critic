"""GAE on hand-computed cases: lambda 1 is the discounted reward-to-go and lambda 0 the one-step TD error; a prefix
break does not reset a trajectory; a turn critic discounts by turns; the length-adaptive lambda follows a
trajectory's length and needs its alpha; ``critic_lambda`` sets the value targets apart from the advantages;
whitening is over the batch; and a turn that does not train gets no advantage."""

import numpy as np
import pytest
from helpers import config

from platoon_critic.config import parse_config
from platoon_critic.gae import Turn, compute_batch, compute_gae, trajectory_lambda


def test_lambda_one_is_the_discounted_reward_to_go():
    values = np.array([0.5, 0.2, 0.1], dtype=np.float32)
    rewards = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    adv, ret = compute_gae(values, rewards, gamma=0.9, lam=1.0)
    expected = np.array([0.9 * 1.0 + 0.81 * 2.0, 1.0 + 0.9 * 2.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(ret, expected, rtol=1e-6)
    np.testing.assert_allclose(adv, expected - values, rtol=1e-6)


def test_lambda_zero_is_the_one_step_td_error():
    values = np.array([0.5, 0.2], dtype=np.float32)
    rewards = np.array([1.0, 3.0], dtype=np.float32)
    adv, _ = compute_gae(values, rewards, gamma=0.5, lam=0.0)
    np.testing.assert_allclose(adv, [1.0 + 0.5 * 0.2 - 0.5, 3.0 - 0.2], rtol=1e-6)


def test_a_prefix_break_does_not_reset_gae():
    """One trajectory, three turns over two rows: the same returns as three turns in one row."""
    cfg = config(gamma=1.0, whitening="none")
    values = [np.zeros(6, dtype=np.float32), np.zeros(4, dtype=np.float32)]
    turns = [Turn(0, 1, 2), Turn(0, 4, 6), Turn(1, 2, 4, reward=3.0)]
    out = compute_batch([turns], values, cfg)
    # turn level: one value position per turn (its first action token), each with the reward-to-go 3
    assert out.critic_mask[0].tolist() == [False, True, False, False, True, False]
    assert out.returns[0][[1, 4]].tolist() == [3.0, 3.0] and out.returns[1][2] == 3.0
    # the turn's advantage covers all its action tokens
    assert out.advantages[0][4:6].tolist() == [3.0, 3.0] and out.actor_mask[1].tolist() == [0, 0, 1, 1]


def test_turn_rewards_are_discounted_by_turns_under_a_turn_critic():
    cfg = config(gamma=0.5, whitening="none")
    values = [np.zeros(3, dtype=np.float32)]
    turns = [Turn(0, 0, 1, reward=-0.5), Turn(0, 1, 2, reward=1.0), Turn(0, 2, 3, reward=2.0)]
    out = compute_batch([turns], values, cfg)
    np.testing.assert_allclose(out.returns[0], [-0.5 + 0.5 * 1.0 + 0.25 * 2.0, 1.0 + 0.5 * 2.0, 2.0], rtol=1e-6)


def test_the_length_adaptive_lambda_grows_with_the_trajectory_clipped_at_0():
    cfg = config(lambda_schedule="length_adaptive", lambda_alpha=0.1)
    assert trajectory_lambda(cfg, 100) == pytest.approx(0.9)
    assert trajectory_lambda(cfg, 5) == 0.0  # 1 - 1/0.5 clipped


@pytest.mark.parametrize(
    "options, message",
    [
        ({"value_granularity": "tokens"}, "value_granularity: one of token, turn"),
        ({"whitening": "typo"}, "whitening: one of token, turn, none"),
        ({"lambda_schedule": "typo"}, "lambda_schedule: one of constant, length_adaptive"),
        ({"lambda_schedule": "length_adaptive", "lambda_alpha": float("inf")}, "lambda_alpha"),
        ({"warmup_steps": 1.5}, "warmup_steps: a whole number"),
        ({"critic": {"url": "http://critic", "num_minibatches": 2.0}}, "critic.num_minibatches: a whole number"),
        ({"critic": {"url": "http://critic", "epochs": 0}}, "critic.epochs: a whole number of at least 1"),
        ({"critic": {"url": "http://critic", "beta2": 1.2}}, r"critic.beta2: a number in \[0, 1\)"),
    ],
)
def test_an_invalid_option_value_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        parse_config({"critic": {"url": "http://critic"}, **options})


def test_length_adaptive_needs_an_alpha_and_constant_takes_none():
    with pytest.raises(ValueError, match="L counts turns"):
        config(lambda_schedule="length_adaptive")
    with pytest.raises(ValueError, match="only used with"):
        config(lambda_alpha=0.05)


def test_critic_lambda_sets_the_value_targets_apart_from_the_advantages():
    cfg = config(gamma=1.0, actor_lambda=0.0, critic_lambda=1.0, whitening="none")
    values = [np.array([0.5, 0.25], dtype=np.float32)]
    out = compute_batch([[Turn(0, 0, 1), Turn(0, 1, 2, reward=1.0)]], values, cfg)
    np.testing.assert_allclose(out.returns[0], [1.0, 1.0])  # Monte Carlo targets (lambda 1)
    np.testing.assert_allclose(out.advantages[0], [0.25 - 0.5, 1.0 - 0.25])  # one-step TD advantages (lambda 0)


def test_whitening_centers_and_scales_the_advantages_over_the_batch():
    cfg = config(whitening="turn")
    values = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]
    trajectories = [[Turn(0, 0, 2, reward=1.0)], [Turn(1, 0, 2, reward=3.0)]]
    out = compute_batch(trajectories, values, cfg)
    flat = np.array([out.advantages[0][0], out.advantages[1][0]])
    assert flat.mean() == pytest.approx(0.0, abs=1e-6) and flat.std() == pytest.approx(1.0, abs=1e-3)
    assert out.metrics["raw_advantages_mean"] == pytest.approx(2.0)


def test_a_turn_that_does_not_train_gets_no_advantage():
    cfg = config(whitening="none")
    out = compute_batch([[Turn(0, 0, 1, train=False), Turn(0, 1, 2, reward=1.0)]], [np.zeros(2, dtype=np.float32)], cfg)
    assert out.actor_mask[0].tolist() == [False, True] and out.advantages[0][0] == 0.0
