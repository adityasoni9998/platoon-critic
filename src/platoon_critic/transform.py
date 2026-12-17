"""The PPO transform: a platoon batch transform that credits a training step's batch with GAE over the critic's values,
and starts the critic's training on it.

The ``rl`` trainer runs its batch transforms on each microbatch of a step before the policy's update; under
``train.num_minibatches: 1`` and ``train.num_microbatches: 1``, which the PPO hook requires, that is once per step, on
the step's whole batch, its stale and failed groups already dropped.  For that batch, :class:`PPOTransform`:

1. rebuilds its trajectories from the rows' tags (:mod:`platoon_critic.trajectories`);
2. runs the critic's forward over its rows, with the critic trained through the step before (the hook awaits each
   training round before the step that started it ends);
3. computes the advantages and value targets, whitened over the batch (:mod:`platoon_critic.gae`);
4. starts the critic's training round on the batch in the background, which runs while the policy updates and which
   the hook awaits as the step ends;
5. returns the batch's rows with their advantages (0 during the critic's warmup, and on positions that train
   nothing), without the tags, which the policy's service does not take.  Rows without tags (entries that PPO does not
   credit, in a mixture, and unscored agents', which the tagging estimator set to 0) pass unchanged.

The rows it returns are copies: the rows of a group stay as they were, tags included, should a checkpoint keep the
group because the step did not commit it.  A batch transform is synchronous, so the critic's forward and GAE block
the trainer's event loop while they run; see the README's limitations.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import numpy as np
import tinker
from platoon.train import BatchTransformContext
from tinker import TensorData

from platoon_critic.critic import CriticRow, forward_blocking
from platoon_critic.gae import compute_batch
from platoon_critic.tags import TAG_KEYS, is_tagged
from platoon_critic.trajectories import collect

if TYPE_CHECKING:
    from platoon_critic.hook import PPOHook


class PPOTransform:
    """Credits each step's batch with the hook's critic (the module's docstring).  The hook builds it and adds it to
    the ``rl`` trainer's batch transforms."""

    def __init__(self, hook: PPOHook) -> None:
        self.hook = hook

    def __call__(self, datums: list[tinker.Datum], context: BatchTransformContext) -> list[tinker.Datum]:
        if context.minibatch_num or context.microbatch_num:
            raise RuntimeError(
                "platoon_critic: the PPO transform credits a step's whole batch, but it got microbatch "
                f"{context.microbatch_num} of minibatch {context.minibatch_num}: set train.num_minibatches and "
                "train.num_microbatches to 1"
            )
        if not any(is_tagged(datum) for datum in datums):
            return datums
        hook, config = self.hook, self.hook.config
        critic = hook.require_critic()
        started = time.monotonic()
        step = collect(datums)
        rows = [datums[index] for index in step.rows]
        values = forward_blocking(critic, rows) if rows else []
        forwarded = time.monotonic()
        result = compute_batch(step.trajectories, values, config)
        warmup = context.train_step < config.warmup_steps
        # The rows' advantages by their index in the batch; none during the critic's warmup.
        advantages = {} if warmup else dict(zip(step.rows, result.advantages, strict=True))
        out = [
            _with_advantages(datum, advantages.get(index)) if is_tagged(datum) else datum
            for index, datum in enumerate(datums)
        ]
        if rows:
            critic_rows = [
                CriticRow(rows[local], result.old_values[local], result.returns[local], result.critic_mask[local])
                for local in range(len(rows))
            ]
            hook.start_critic_round(asyncio.get_running_loop().create_task(critic.train(critic_rows)))
        metrics = dict(result.metrics)
        metrics.update(
            warmup=float(warmup),
            trajectories=float(len(step.trajectories)),
            turns=float(sum(len(turns) for turns in step.trajectories)),
            critic_forward_seconds=forwarded - started,
            credit_seconds=time.monotonic() - started,
        )
        hook.record(metrics)
        return out


def _with_advantages(datum: tinker.Datum, advantages: np.ndarray | None) -> tinker.Datum:
    """A copy of ``datum`` without the PPO tags and with ``advantages`` (None, during the critic's warmup: 0
    everywhere, the row training on nothing)."""

    inputs = {key: value for key, value in datum.loss_fn_inputs.items() if key not in TAG_KEYS}
    if advantages is None:
        advantages = np.zeros(len(inputs["target_tokens"].data), dtype=np.float32)
    inputs["advantages"] = TensorData.from_numpy(advantages)
    return tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs)
