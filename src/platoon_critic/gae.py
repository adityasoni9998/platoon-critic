"""The advantages and value targets of a batch of trajectories, from the critic's values: pure numpy, without
platoon or Tinker.

A trajectory is a sequence of turns (:class:`Turn`), each a model call's action tokens in one of the batch's rows,
in the order the agent made them; its turns may lie in several rows (a prefix break, or a context compaction), and
GAE runs over all of them, never resetting at a row's end.  A *decision* is what the critic values, and what
``gamma`` and lambda count: each action token under ``value_granularity: token``, each turn under ``turn``, whose
value is the critic's at its first action token.  A turn's reward comes after its last action token, so it is put on
its last decision, and a trajectory's end bootstraps from 0.

GAE runs in the lambda-return form, in double precision, so that lambda 1 gives the discounted reward-to-go exactly,
however large the values.  The actor's advantages use ``actor_lambda`` (or, under ``lambda_schedule:
length_adaptive``, each trajectory's own lambda), and the critic's value targets ``critic_lambda`` when it is set.  A
turn's advantage covers every action token of the turn.  ``whitening`` then centers the advantages on the batch's
mean and scales them by ``sqrt(std^2 + 1e-8)``, over its action tokens or its turns.

Every reward is discounted with the one ``gamma``.  Discounting parts of a reward with gammas of their own (a gamma of
0 for a turn's immediate reward, say) is exact only at lambda 1 with one value per decision: at lambda < 1, GAE
bootstraps from the next decision's value, which counts the next turn's own parts too.  It needs a value head per
part, which is not built.

The batch's metrics (``ppo/<name>``, which the PPO hook logs with the step that trains the batch):

* ``old_values_*`` and ``returns_*`` (mean, std, min, max): the critic's values and its targets, over value positions;
* ``raw_advantages_*`` and ``normalized_advantages_*``: the advantages before and after whitening, over what whitening
  counts (action tokens, or turns);
* ``explained_variance``: the share of the targets' variance the values explain, 1 - Var(returns - values) /
  Var(returns) (1 a perfect critic, 0 or less no better than the targets' mean); absent when the targets do not vary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from platoon_critic.config import PPOConfig

# Whitening's divisor is sqrt(std^2 + WHITENING_EPS), so a batch whose advantages do not vary is not divided by 0.
WHITENING_EPS = np.float32(1e-8)


@dataclass
class Turn:
    """One model call of a trajectory: the index of its row in the batch, its action tokens ``[start, end)`` in the
    row's target coordinates, whether it trains, and its reward (its turn rewards, and on the last turn under
    ``reward_mode: terminal``, the trajectory's reward)."""

    row: int
    start: int
    end: int
    train: bool = True
    reward: float = 0.0


@dataclass
class BatchAdvantages:
    """What :func:`compute_batch` gives each row, aligned to its target tokens: the actor's advantages, the critic's
    value targets and the values the batch was credited with, which positions the actor trains on and which the
    critic regresses, and the batch's metrics (the module's docstring)."""

    advantages: list[NDArray[np.float32]]
    returns: list[NDArray[np.float32]]
    old_values: list[NDArray[np.float32]]
    actor_mask: list[NDArray[np.bool_]]
    critic_mask: list[NDArray[np.bool_]]
    metrics: dict[str, float]


def compute_gae(
    values: NDArray[np.float32], rewards: NDArray[np.float32], gamma: float, lam: float
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """GAE over one trajectory's decisions, bootstrapping from 0 at its end: ``(advantages, returns)``.  The
    lambda-return recurrence, in double precision: ``R_t = r_t + gamma * ((1 - lam) * V_{t+1} + lam * R_{t+1})`` and
    ``A_t = R_t - V_t``, so that ``lam = 1`` gives the discounted reward-to-go exactly."""

    value_list, reward_list = values.tolist(), rewards.tolist()
    return_list = [0.0] * len(value_list)
    next_return = next_value = 0.0
    for index in reversed(range(len(value_list))):
        return_list[index] = reward_list[index] + gamma * ((1 - lam) * next_value + lam * next_return)
        next_return, next_value = return_list[index], value_list[index]
    returns = np.asarray(return_list, dtype=values.dtype)
    return returns - values, returns


def trajectory_lambda(config: PPOConfig, decisions: int) -> float:
    """The actor's lambda for a trajectory of ``decisions`` decisions: ``actor_lambda``, or under
    ``length_adaptive``, ``1 - 1 / (lambda_alpha * decisions)`` clipped to [0, 1]."""

    if config.lambda_schedule == "constant":
        return config.actor_lambda
    return float(np.clip(1.0 - 1.0 / (config.lambda_alpha * max(decisions, 1)), 0.0, 1.0))


def compute_batch(
    trajectories: list[list[Turn]], values: list[NDArray[np.float32]], config: PPOConfig
) -> BatchAdvantages:
    """The advantages and value targets of the batch's rows (the module's docstring), from the critic's ``values``,
    one per target token of each row.  A ``ValueError`` for a turn whose tokens lie outside its row."""

    token = config.value_granularity == "token"
    advantages = [np.zeros_like(v, dtype=np.float32) for v in values]
    returns = [np.zeros_like(v, dtype=np.float32) for v in values]
    actor_mask = [np.zeros(v.shape, dtype=np.bool_) for v in values]
    critic_mask = [np.zeros(v.shape, dtype=np.bool_) for v in values]

    for turns in trajectories:
        if not turns:
            continue
        for turn in turns:
            if not 0 <= turn.start < turn.end <= len(values[turn.row]):
                raise ValueError(f"turn tokens [{turn.start}, {turn.end}) outside row {turn.row}")
        sizes = [(t.end - t.start) if token else 1 for t in turns]
        decision_values = np.concatenate(
            [values[t.row][t.start : t.end] if token else values[t.row][t.start : t.start + 1] for t in turns]
        ).astype(np.float32)
        # A turn's reward comes after its last action token, so it goes on the turn's last decision.
        decision_rewards = np.zeros_like(decision_values)
        offset = 0
        for turn, size in zip(turns, sizes, strict=True):
            decision_rewards[offset + size - 1] = turn.reward
            offset += size
        lam = trajectory_lambda(config, len(decision_values))
        adv, targets = compute_gae(decision_values, decision_rewards, config.gamma, lam)
        if config.critic_lambda is not None:  # decoupled: the targets with the critic's own lambda
            _, targets = compute_gae(decision_values, decision_rewards, config.gamma, config.critic_lambda)

        offset = 0
        for turn, size in zip(turns, sizes, strict=True):
            row, start, end = turn.row, turn.start, turn.end
            advantages[row][start:end] = adv[offset : offset + size]  # a turn's one advantage covers its tokens
            returns[row][start : start + size] = targets[offset : offset + size]
            actor_mask[row][start:end] = turn.train
            critic_mask[row][start : start + size] = turn.train
            offset += size

    old_values = [np.where(c, v, np.float32(0)).astype(np.float32) for v, c in zip(values, critic_mask, strict=True)]
    returns = [np.where(c, r, np.float32(0)) for r, c in zip(returns, critic_mask, strict=True)]
    advantages = [np.where(m, a, np.float32(0)) for a, m in zip(advantages, actor_mask, strict=True)]
    metrics = value_metrics(old_values, returns, critic_mask)
    advantage_mask = critic_mask if config.whitening == "turn" else actor_mask
    metrics.update(_stats("raw_advantages", advantages, advantage_mask))
    if config.whitening != "none":
        flat = _flat(advantages, advantage_mask)
        if flat.size:
            mean, std = flat.mean(), flat.std()
            scale = np.sqrt(std * std + WHITENING_EPS)
            advantages = [np.where(m, (a - mean) / scale, np.float32(0)) for a, m in zip(advantages, actor_mask)]
    metrics.update(_stats("normalized_advantages", advantages, advantage_mask))
    advantages = [a.astype(np.float32) for a in advantages]
    return BatchAdvantages(advantages, returns, old_values, actor_mask, critic_mask, metrics)


def _flat(arrays: list[NDArray], masks: list[NDArray[np.bool_]]) -> NDArray:
    """The masked positions of every row, as one array."""

    parts = [a[m] for a, m in zip(arrays, masks, strict=True) if m.any()]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def _stats(label: str, arrays: list[NDArray], masks: list[NDArray[np.bool_]]) -> dict[str, float]:
    """``<label>_mean``, ``_std``, ``_min`` and ``_max`` over the masked positions; nothing when there are none."""

    flat = _flat(arrays, masks)
    if not flat.size:
        return {}
    return {
        f"{label}_mean": float(flat.mean()),
        f"{label}_std": float(flat.std()),
        f"{label}_min": float(flat.min()),
        f"{label}_max": float(flat.max()),
    }


def value_metrics(
    old_values: list[NDArray], returns: list[NDArray], critic_mask: list[NDArray[np.bool_]]
) -> dict[str, float]:
    """The values' and the targets' statistics, and the explained variance (the module's docstring)."""

    metrics = {**_stats("old_values", old_values, critic_mask), **_stats("returns", returns, critic_mask)}
    metrics.update(explained_variance(_flat(returns, critic_mask), _flat(old_values, critic_mask)))
    return metrics


def explained_variance(returns: NDArray, values: NDArray) -> dict[str, float]:
    """``explained_variance``, the share of the targets' variance the values explain (the module's docstring); nothing
    when the targets do not vary."""

    r, v = returns.astype(np.float64), values.astype(np.float64)
    if not r.size or r.var() == 0:
        return {}
    return {"explained_variance": float(1.0 - (r - v).var() / r.var())}
