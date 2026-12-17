"""``trainer_options.hooks: [{hook: platoon_critic:PPOHook, options: {...}}]``: the step hook that runs PPO in platoon's
``rl`` trainer.  Its options are :class:`~platoon_critic.config.PPOConfig`.

* As the run builds it (``from_run``), it checks the config (the ``rl`` trainer, one minibatch of one microbatch per
  step, the stale filter by group, an entry credited by ``platoon_critic:Tags``) and adds the PPO transform
  (:mod:`platoon_critic.transform`) to the trainer's batch transforms, which credits each step's batch.
* As the run launches (``published``, ``launch``), it connects to the critic's server (asking again while the server
  still holds the critic of a run before), and on a resume restores the critic saved with the checkpoint it resumes
  from.  A critic it cannot connect to or restore stops the run there, and so does a resume past step 0 from a
  checkpoint that names no critic (``resume``).
* As each step ends (``drain``), it awaits the critic's training round the step's transform started, which ran while
  the policy updated: the actor and the critic both finish training on the step's batch before the step publishes,
  and the next step's batch is credited by the critic trained through this one.  It then logs the step's PPO metrics
  (``published``), under ``ppo/``.
* With each full checkpoint (``checkpoint_state``), it saves the critic, weights and optimizer state, and records the
  saved state's path in the checkpoint's row (``loop_state.platoon_critic``), so that a resume pairs the policy and the
  critic of the same step.

Step metrics in addition to :mod:`platoon_critic.gae`: ``warmup`` (1 during the critic's warmup), ``trajectories``,
``turns``, ``critic_forward_seconds`` and ``credit_seconds`` (the forward, GAE and whitening, during
which the trainer's event loop waits), and the critic's round: ``critic_value_loss``, ``critic_value_clipfrac``,
``critic_optimizer_steps``, ``critic_train_seconds`` and the server's optimizer metrics (``critic_optim_<name>``).

``checkpoint.keep_recovery`` deletes the policy's old recovery checkpoints, not the critic's saves of them, which stay
on the critic's server; recovery checkpoints are off by default (``checkpoint.recovery_every``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Mapping

import platoon.experimental as px
from platoon.utils.config import ConfigError

from platoon_critic.config import PPOConfig, parse_config
from platoon_critic.critic import Critic, TinkerCritic
from platoon_critic.transform import PPOTransform

logger = logging.getLogger(__name__)
# The hook's key in each full checkpoint's loop_state: {"critic_path": ...}.
STATE_KEY = "platoon_critic"
METRIC_PREFIX = "ppo/"


class PPOHook(px.StepHookBase):
    """Runs PPO in the ``rl`` trainer (the module's docstring)."""

    name = "platoon_critic"
    keys = (STATE_KEY,)

    def __init__(self, config: PPOConfig, base_model: str) -> None:
        self.config = config
        self.base_model = config.critic.base_model or base_model
        self.critic: Critic | None = None
        self._resume_path: str | None = None
        self._round: asyncio.Task | None = None
        self._round_started = 0.0
        self._metrics: dict[str, float] = {}

    @classmethod
    def from_run(cls, run: Any, options: Mapping[str, Any]) -> PPOHook:
        """The hook the config attaches, built before any service opens: its options parsed, the config checked, and
        the PPO transform added to the trainer's batch transforms.  A ``ValueError`` (exit 78) names what is wrong."""

        config = parse_config(options)
        problems = config_problems(run.config)
        if problems:
            raise ValueError("platoon_critic:PPOHook: " + "; ".join(problems))
        if run.config.train.workflow_config.rollout_isolation == "inprocess":
            logger.warning(
                "platoon_critic: the critic's forward and GAE block the trainer's event loop at each step (about two "
                "minutes for 512 long trajectories), which pauses every rollout under rollout_isolation: inprocess; "
                "consider train.workflow_config.rollout_isolation: process"
            )
        hook = cls(config, run.config.train.model_name)
        run.trainer.batch_transforms.append(PPOTransform(hook))  # the rl trainer's, config_problems made sure
        return hook

    # -------- what the transform calls --------

    def require_critic(self) -> Critic:
        """The connected critic; a ``RuntimeError`` that says why when there is none."""

        if self.critic is None:
            raise RuntimeError("platoon_critic: the critic is not connected (the run did not launch)")
        return self.critic

    def start_critic_round(self, task: asyncio.Task) -> None:
        """Keep the critic's training round on the step's batch, which ``drain`` awaits."""

        if self._round is not None and not self._round.done():
            raise RuntimeError("platoon_critic: a critic round started before the previous one was awaited")
        self._round, self._round_started = task, time.monotonic()

    def record(self, metrics: Mapping[str, float]) -> None:
        """Keep the step's credit metrics, which ``published`` logs with the step."""

        self._metrics.update(metrics)

    # -------- the step hook --------

    async def drain(self, end: px.StepEnd) -> None:
        """Await the critic's round on the step's batch: both models finish training on it before the step publishes."""

        await self._await_round()

    async def published(self, end: px.StepEnd) -> None:
        """At launch, connect to the critic (and restore it on a resume); at a step's end, log its PPO metrics."""

        if end.kind == "launch":
            await self._connect()
            return
        if self._metrics:
            end.tracker.scalar(**{METRIC_PREFIX + key: value for key, value in self._metrics.items()})
            self._metrics = {}

    async def checkpoint_state(self, name: str) -> dict[str, Any]:
        """Save the critic with checkpoint ``name``, after its round on the step's batch: its path, for the row.

        Platoon saves a start's launch checkpoint before the hooks hear of the launch, so before the critic connects:
        that row keeps the path the start resumes the critic from (nothing trained it since), and a start that resumes
        from it restores the same critic."""

        await self._await_round()  # a round a step started and did not drain (an interrupt) trains before the save
        if self.critic is None:
            return {STATE_KEY: {"critic_path": self._resume_path} if self._resume_path else {}}
        path = await self.critic.save(f"ppo-critic-{name}")
        logger.info("platoon_critic: critic saved with checkpoint %s: %s", name, path)
        return {STATE_KEY: {"critic_path": path}}

    def resume(self, start: Any) -> None:
        """Keep the critic state of the checkpoint a resume starts from, which ``published`` restores at launch.  A
        fresh run (``start.record`` None) has none, nor does a fresh run's launch checkpoint, at step 0: nothing had
        trained the critic.  A later checkpoint without one, such as that of a run trained without this hook, stops the
        start with a ``ConfigError`` (exit 78): its policy would train on the advantages of a new critic, whose warmup
        counts the run's steps and may be over."""

        if start.record is None:
            return
        self._resume_path = (start.loop_state.get(STATE_KEY) or {}).get("critic_path")
        if start.step > 0 and not self._resume_path:
            raise ConfigError(
                f"checkpoint {start.record.name}, at step {start.step}, names no critic (loop_state.{STATE_KEY}."
                "critic_path), so a resume from it would train the policy with a new one: resume a run that "
                "platoon_critic:PPOHook trained, or start a new run"
            )

    # -------- internals --------

    async def _connect(self) -> None:
        """Connect to the critic's server, and restore the critic a resume started from, or load the weights a new run's
        critic starts from (``critic.init_from``).  An error of any of them stops the run as it launches."""

        if self.critic is not None:
            return
        critic = await TinkerCritic.connect(self.config.critic, self.base_model)
        if self._resume_path:
            await critic.load(self._resume_path)
            logger.info("platoon_critic: critic restored from %s", self._resume_path)
        elif self.config.critic.init_from:
            await critic.load_weights(self.config.critic.init_from)
            logger.info("platoon_critic: critic starts from the weights of %s", self.config.critic.init_from)
        self.critic = critic

    async def _await_round(self) -> None:
        """Await the critic's latest round, if one is open, and keep its metrics."""

        if self._round is None:
            return
        task, self._round = self._round, None
        metrics, _ = await task
        metrics["train_seconds"] = time.monotonic() - self._round_started
        self._metrics.update({f"critic_{key}": value for key, value in metrics.items()})


def config_problems(config: Any) -> list[str]:
    """What the PPO hook refuses of ``config``: a trainer other than ``rl``, a step of several minibatches or
    microbatches (the transform credits the step's whole batch at once), the stale filter by datum (which would drop
    part of a trajectory), and no environment entry credited by ``platoon_critic:Tags``.  For those entries, it also
    refuses what changes their rows between tagging and the transform, judged by the advantages the converter loaded
    rather than PPO's: error filtering (``filter_errors``, which masks error calls of trajectories rewarded above 0 and
    drops rows left without an action token), sampling out subagents' rows (``subagent_datum_keep_probability`` below
    1, which leaves gaps in a trajectory), and a group admission other than ``all`` (``informative`` would reject every
    failed rollout of a group of one)."""

    problems = []
    if config.trainer != "rl":
        problems.append(f"trainer: rl, got {config.trainer!r}")
    train = config.train
    if train.num_minibatches != 1 or train.num_microbatches != 1:
        problems.append(
            "train.num_minibatches and train.num_microbatches: 1 each, so that PPO credits the step's whole batch at "
            f"once, got {train.num_minibatches} and {train.num_microbatches}"
        )
    if train.stale_filter != "group":
        problems.append("train.stale_filter: group, so that a trajectory trains whole or not at all")
    tagged = [entry for entry in config.environments if _credits_with_tags(entry)]
    if not tagged:
        problems.append("an environment entry with credit: platoon_critic:Tags, whose rows PPO credits")
    run = train.workflow_config
    # An entry's workflow_kwargs sets filter_errors for every entry's groups (platoon refuses it set in both places).
    kwargs = [
        entry.workflow_kwargs["filter_errors"]
        for entry in config.environments
        if "filter_errors" in entry.workflow_kwargs
    ]
    for entry in tagged:
        where = f"environments[{entry.label}]"
        own = entry.workflow_config
        filter_errors = any(kwargs) if kwargs else own.get("filter_errors", run.filter_errors)
        if filter_errors:
            problems.append(f"{where}: filter_errors: false, so that no row is masked or dropped before PPO credits it")
        if own.get("subagent_datum_keep_probability", run.subagent_datum_keep_probability) < 1:
            problems.append(
                f"{where}: subagent_datum_keep_probability: 1, so that a subagent's trajectory trains whole"
            )
        admission = entry.group_admission or train.group_admission
        if admission != "all":
            problems.append(
                f"{where}: group_admission: all, got {admission!r}, so that no rollout is rejected by the "
                "converter's advantages before PPO credits it"
            )
    return problems


def _credits_with_tags(entry: Any) -> bool:
    """Whether an environment entry is credited by ``platoon_critic:Tags``."""

    credit = entry.credit or ""
    return "platoon_critic" in credit and "Tags" in credit
