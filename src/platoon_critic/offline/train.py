"""The offline critic's training loop (:func:`train`): batches of rendered rollouts, a training round of the critic
on each, and validation.

The rollouts are found once (:mod:`~platoon_critic.offline.harbor`) and trained on in a seeded order, a new one for each
epoch (platoon's ``DatasetCursor``, the sft trainer's).  A step takes the next ``batch_size`` of them, an epoch's last
step what is left, and processes of their own read and render them; those that cannot be trained on are left out of the
step. The critic first scores the batch when lambda is below 1, value clipping is enabled, or PAC needs the
pre-update probabilities (:func:`needs_values`).

A step's metrics are logged under ``train/ppo/``, with the names a PPO run's have there: ``explained_variance``,
``old_values_*`` and ``returns_*`` (:mod:`platoon_critic.gae`), of the values from before the step's update, and the
critic's round as ``critic_*`` (:meth:`TinkerCritic.train`).  The validation rollouts' are under ``val/ppo/``, with the
same names. Validation always logs mean squared error as ``critic_value_loss``. BCE runs also log ``critic_bce``
over the same value positions.

A checkpoint is the critic's weights and optimizer state, on its server, and a row in the run directory's
``checkpoints.jsonl``: the step, where the cursor stands (``epoch``, ``position``), and the critic's path.  A run whose
directory holds one resumes from the last.  An interrupt (SIGINT or SIGTERM) ends the run after its step, with a
checkpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import logging
import multiprocessing
import os
import signal
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from platoon.train.supervised.cursor import DatasetCursor
from platoon.train.tinker.proxy import build_renderer
from platoon.utils.config import ConfigError, save_config
from platoon.utils.stats_logger import StatsLogger
from tinker_cookbook.renderers import Renderer

from platoon_critic.critic import Critic, TinkerCritic
from platoon_critic.gae import Turn, explained_variance, value_metrics
from platoon_critic.offline.atif import Unreadable, read_conversation
from platoon_critic.offline.config import TrainCriticConfig, load_privileged_info
from platoon_critic.offline.harbor import Rollout, find_rollouts
from platoon_critic.offline.render import CriticTrajectory, build_critic_trajectory, render

logger = logging.getLogger(__name__)
CHECKPOINTS = "checkpoints.jsonl"
# Where the rl trainer logs the PPO hook's metrics (``ppo/``, under its own ``train/``).
TRAIN_PREFIX = "train/ppo"
VAL_PREFIX = "val/ppo"

# -------- the rollouts --------


def read_rollouts(config: TrainCriticConfig) -> tuple[list[Rollout], list[Rollout]]:
    """The rollouts to train on, and those to validate on."""

    data = config.dataset
    return _found(data.train_paths, data.reward_key), _found(data.validation_paths, data.reward_key)


def _found(paths: list[str], reward_key: str) -> list[Rollout]:
    if not paths:
        return []
    try:
        rollouts, skipped = find_rollouts(paths, reward_key)
    except ValueError as error:
        raise ConfigError(f"dataset: {error}") from error
    logger.info(
        "%s: %d rollouts, mean reward %.3f; left out: %s",
        ", ".join(paths),
        len(rollouts),
        np.mean([each.reward for each in rollouts]),
        dict(skipped) or "none",
    )
    return rollouts


# -------- rendering --------

_renderer: Renderer | None = None  # a rendering process's
_privileged_info: Callable[[str], str | None] | None = None


def _start_renderer(
    model_name: str,
    renderer_name: str,
    renderer_kwargs: dict[str, Any],
    package: str | None,
    privileged_info: str | None,
) -> None:
    global _renderer, _privileged_info
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the training process ends its renderers
    if package:
        importlib.import_module(package)
    _privileged_info = load_privileged_info(privileged_info)
    _, _renderer = build_renderer(model_name, renderer_name, renderer_kwargs or None)


def _render(rollout: Rollout) -> tuple[NDArray[np.int32], list[Turn]] | str:
    assert _renderer is not None
    try:
        conversation = read_conversation(rollout.path / "agent" / "trajectory.json")
        info = _privileged_info(rollout.task) if _privileged_info is not None else None
        if info is not None and not isinstance(info, str):
            raise TypeError(f"privileged_info({rollout.task!r}) must return str or None")
        return render(_renderer, conversation, info)
    except Unreadable as reason:
        return str(reason)


def render_pool(config: TrainCriticConfig) -> ProcessPoolExecutor:
    """The processes that read and render trajectories."""

    return ProcessPoolExecutor(
        config.critic_pretrain.render_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_renderer,
        initargs=(
            config.ppo.critic.base_model,
            config.critic_pretrain.renderer_name,
            config.critic_pretrain.renderer_kwargs,
            config.critic_pretrain.package,
            config.critic_pretrain.privileged_info,
        ),
    )


async def read_trajectories(
    rollouts: list[Rollout], config: TrainCriticConfig, pool: Executor, skipped: Counter[str]
) -> list[CriticTrajectory]:
    """``rollouts`` read and rendered in ``pool``, ready to train on; ``skipped`` counts those left out, by reason."""

    loop = asyncio.get_running_loop()
    rendered = await asyncio.gather(*(loop.run_in_executor(pool, _render, rollout) for rollout in rollouts))
    trajectories = []
    for rollout, each in zip(rollouts, rendered, strict=True):
        if isinstance(each, str):
            skipped[each] += 1
        elif (ready := build_critic_trajectory(rollout, *each, config)) is None:
            skipped["longer than max_tokens"] += 1
        else:
            trajectories.append(ready)
    return trajectories


# -------- the run --------


def run_directory(config: TrainCriticConfig) -> Path:
    return Path(config.log_path, config.stats.experiment_name, config.stats.trial_name)


def needs_values(config: TrainCriticConfig) -> bool:
    """Whether a round needs the critic's values of its batch first (the module's docstring)."""

    critic = config.ppo.critic
    return config.ppo.critic_lambda < 1 or critic.value_clip is not None or critic.proximal_beta > 0


async def forward_values(critic: Critic, trajectories: list[CriticTrajectory], config: TrainCriticConfig) -> None:
    """Set the critic's values of ``trajectories``, from a forward over them."""

    values = await critic.forward([each.row.datum for each in trajectories])
    for each, value in zip(trajectories, values, strict=True):
        each.set_values(value, config)


async def train(config: TrainCriticConfig) -> None:
    """Train a critic as ``config`` says, resuming the run its directory holds, if any."""

    critic_config = config.ppo.critic
    if not (critic_config.api_key or os.environ.get("TINKER_API_KEY")):
        raise ConfigError("ppo.critic.api_key: the critic server's Tinker API key, or set TINKER_API_KEY")
    rollouts, val_rollouts = read_rollouts(config)
    run_dir = run_directory(config)
    start = last_checkpoint(run_dir, rollouts)
    save_config(config, run_dir / "config.yaml")
    with render_pool(config) as pool:
        try:
            # A renderer that cannot be built stops the run here, before the critic is asked for.
            await asyncio.wrap_future(pool.submit(_render, rollouts[0]))
            critic = await TinkerCritic.connect(critic_config, critic_config.base_model)
            if start:
                await critic.load(start["critic_path"])
                logger.info("Resuming from step %d: %s", start["step"], start["critic_path"])
            elif critic_config.init_from:
                await critic.load_weights(critic_config.init_from)
            stats_config = config.stats.to_stats_logger_config(config.log_path)
            if start and start.get("wandb_run_id"):
                stats_config.wandb.resume_run_id = start["wandb_run_id"]
            with StatsLogger(stats_config, exp_config=config) as stats:
                await CriticPretrainRun(config, critic, stats, rollouts, val_rollouts, pool).run(start)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


class CriticPretrainRun:
    """One start of a run, its critic connected."""

    def __init__(
        self,
        config: TrainCriticConfig,
        critic: Critic,
        stats: StatsLogger,
        rollouts: list[Rollout],
        val_rollouts: list[Rollout],
        pool: Executor,
    ) -> None:
        self.config, self.critic, self.stats = config, critic, stats
        self.rollouts, self.val_rollouts, self.pool = rollouts, val_rollouts, pool
        self.stopping = False

    async def run(self, start: dict[str, Any] | None = None) -> None:
        """Train from ``start``, a row of ``checkpoints.jsonl`` (None: from the beginning), to the end."""

        config, options = self.config, self.config.critic_pretrain
        cursor = DatasetCursor(len(self.rollouts), seed=options.seed, fingerprint=fingerprint(self.rollouts))
        step = 0
        if start:
            step, cursor.epoch, cursor.position = start["step"], start["epoch"], start["position"]
        self._stop_on_signals()
        val = await self._val_trajectories()
        if step == 0:
            await self._validate(step, val)
        saved = validated = step
        skipped: Counter[str] = Counter()
        while (
            not self.stopping
            and cursor.epoch < options.num_epochs
            and (options.max_training_steps is None or step < options.max_training_steps)
        ):
            began, epoch = time.monotonic(), cursor.epoch
            taken = [self.rollouts[index] for index in cursor.take(options.batch_size)]
            batch = await read_trajectories(taken, config, self.pool, skipped)
            if not batch:
                continue
            rendered = time.monotonic() - began
            if needs_values(config):
                await forward_values(self.critic, batch, config)
            round_metrics, values = await self.critic.train([each.row for each in batch])
            if not needs_values(config):  # no forward gave them: those the training computed, before its update
                for each, value in zip(batch, values, strict=True):
                    each.set_values(value, config)
            step += 1
            metrics = {f"critic_{key}": value for key, value in round_metrics.items()}
            metrics.update(_batch_metrics(batch), render_seconds=rendered, step_seconds=time.monotonic() - began)
            metrics["rollouts_skipped"] = float(skipped.total())
            self.stats.log(step, metrics, epoch=epoch, prefix=TRAIN_PREFIX, force=True)
            if options.eval_every and step % options.eval_every == 0:
                await self._validate(step, val)
                validated = step
            if options.save_every and step % options.save_every == 0:
                await self._save(step, cursor)
                saved = step
        if skipped:
            logger.info("Rollouts left out as they were read: %s", dict(skipped))
        if saved != step:
            await self._save(step, cursor)
        if validated != step and not self.stopping:
            await self._validate(step, val)

    def _stop_on_signals(self) -> None:
        loop = asyncio.get_running_loop()

        def stop(number: signal.Signals) -> None:
            logger.warning("%s: stopping after this step, with a checkpoint; again to stop at once", number.name)
            self.stopping = True
            loop.remove_signal_handler(number)

        for number in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(number, stop, number)

    async def _val_trajectories(self) -> list[CriticTrajectory]:
        """The validation rollouts, rendered; they stay in memory."""

        skipped: Counter[str] = Counter()
        trajectories = await read_trajectories(self.val_rollouts, self.config, self.pool, skipped)
        if skipped:
            logger.info("Validation rollouts left out: %s", dict(skipped))
        return trajectories

    async def _validate(self, step: int, trajectories: list[CriticTrajectory]) -> None:
        if not trajectories:
            return
        began = time.monotonic()
        await forward_values(self.critic, trajectories, self.config)
        metrics = _batch_metrics(trajectories)
        bce = self.config.ppo.critic.loss == "bce"
        targets = np.concatenate([t.row.returns[t.row.critic_mask] for t in trajectories])
        values = np.concatenate([t.row.old_values[t.row.critic_mask] for t in trajectories])
        metrics.update(_validation_losses(targets, values, bce=bce))
        paths = self.config.dataset.validation_paths
        if len(paths) > 1:
            # Use the same predictions, with each path's own target and residual variances.
            grouped = defaultdict(list)
            for trajectory in trajectories:
                grouped[trajectory.rollout.path.parent].append(trajectory.row)
            names = [Path(path).name for path in paths]
            if len(set(names)) != len(names) or not all(names):
                names = [f"path_{i}" for i in range(len(paths))]
            for path, name in zip(paths, names, strict=True):
                if rows := grouped.get(Path(path)):
                    targets = np.concatenate([r.returns[r.critic_mask] for r in rows])
                    values = np.concatenate([r.old_values[r.critic_mask] for r in rows])
                    split = _validation_losses(targets, values, bce=bce)
                    split.update(explained_variance(targets, values))
                    for key, value in split.items():
                        metrics[f"{name}/{key}"] = value
        metrics["seconds"] = time.monotonic() - began
        self.stats.log(step, metrics, prefix=VAL_PREFIX, force=True)

    async def _save(self, step: int, cursor: DatasetCursor) -> None:
        path = await self.critic.save(f"offline-critic-{step}")
        row = {
            "step": step,
            "epoch": cursor.epoch,
            "position": cursor.position,
            "critic_path": path,
            "rollouts": fingerprint(self.rollouts),
            "wandb_run_id": self.stats.wandb_run_id,
        }
        with open(run_directory(self.config) / CHECKPOINTS, "a") as file:
            file.write(json.dumps(row) + "\n")
        logger.info("Critic saved at step %d: %s", step, path)


def _validation_losses(targets: NDArray, values: NDArray, *, bce: bool) -> dict[str, float]:
    losses = {"critic_value_loss": float(np.mean((targets - values) ** 2))}
    if bce:
        if not np.all((targets >= 0) & (targets <= 1) & (values >= 0) & (values <= 1)):
            raise ValueError("BCE validation requires targets and predictions in [0, 1]")
        # Scoring returns probabilities. A sigmoid can round to exactly zero or one.
        log_p = np.log(np.maximum(values, 1e-12))
        log_q = np.log(np.maximum(1 - values, 1e-12))
        losses["critic_bce"] = float(-np.mean(targets * log_p + (1 - targets) * log_q, dtype=np.float64))
    return losses


def _batch_metrics(batch: list[CriticTrajectory]) -> dict[str, float]:
    rows = [each.row for each in batch]
    return {
        **value_metrics([r.old_values for r in rows], [r.returns for r in rows], [r.critic_mask for r in rows]),
        "trajectories": float(len(batch)),
        "turns": float(sum(len(each.turns) for each in batch)),
        "tokens": float(sum(len(each.row.returns) for each in batch)),
        "truncated": float(np.mean([each.truncated for each in batch])),
        "reward_mean": float(np.mean([each.rollout.reward for each in batch])),
    }


def fingerprint(rollouts: list[Rollout]) -> str:
    """What a resume compares: the rollouts in their order, which a checkpoint's position counts."""

    return hashlib.sha256("\n".join(f"{each.path} {each.reward}" for each in rollouts).encode()).hexdigest()[:16]


def last_checkpoint(run_dir: Path, rollouts: list[Rollout]) -> dict[str, Any] | None:
    """The last row of the run's ``checkpoints.jsonl``, or None for a new run.  A ``ConfigError`` when the run trained
    on other rollouts: the row's position would name others in this run's order."""

    try:
        rows = (run_dir / CHECKPOINTS).read_text().splitlines()
    except FileNotFoundError:
        return None
    if not rows:
        return None
    row = json.loads(rows[-1])
    if row["rollouts"] != fingerprint(rollouts):
        raise ConfigError(
            f"{run_dir} holds a run on other rollouts, which this config cannot resume: give stats.trial_name a new "
            "name"
        )
    return row
