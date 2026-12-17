"""The options of offline critic training (:class:`TrainCriticConfig`), a YAML file as ``platoon-critic train``
loads it: platoon's config loading, so ``extends:`` and ``key=value`` overrides work, and an unknown or invalid option
stops the run before anything starts (exit 78).

``ppo`` takes the PPO hook's options (:class:`~platoon_critic.config.PPOConfig`): match the downstream PPO run's
``gamma``, ``critic_lambda`` and ``value_granularity``, and its renderer.  ``critic_lambda`` must be
set: there is no actor here to share a lambda with.  What concerns the actor alone (``actor_lambda``,
``lambda_schedule``, ``whitening``, ``warmup_steps``) has no effect, though a token critic must still name a
``whitening`` it allows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from platoon.registry import import_from_string
from platoon.train.config_defs import StatsConfig

from platoon_critic.config import PPOConfig, _check_choice, _check_count


def load_privileged_info(path: str | None) -> Callable[[str], str | None] | None:
    """Resolve a task's reference information provider at config load and in each rendering process."""
    if path is None:
        return None
    try:
        provider = import_from_string(path)
    except (ImportError, AttributeError, ValueError) as exc:
        raise ValueError(f"critic_pretrain.privileged_info: cannot import {path!r}: {exc}") from exc
    if not callable(provider):
        raise ValueError(f"critic_pretrain.privileged_info: {path!r} is not callable")
    return provider


@dataclass(frozen=True)
class DatasetConfig:
    """The ``dataset`` section.  A path is a directory of rollouts, each a directory with its ``result.json`` (the
    reward) and its ``agent/trajectory.json`` (ATIF), as Harbor writes them."""

    # The directories of rollouts to train on.
    train_paths: list[str]
    # Those to validate on, on every rollout they hold (none: no validation).
    validation_paths: list[str] = field(default_factory=list)
    # Which of a rollout's rewards is its outcome (Harbor's verifier may give several, by name).
    reward_key: str = "reward"

    def __post_init__(self) -> None:
        if not self.train_paths:
            raise ValueError("dataset.train_paths: at least one directory of rollouts, got none")


@dataclass(frozen=True)
class CriticPretrainConfig:
    """The ``critic_pretrain`` section: how trajectories are rendered, and the training loop."""

    # The renderer of the policy the critic will value: its run's renderer_name and renderer_kwargs.
    renderer_name: str
    renderer_kwargs: dict[str, Any] = field(default_factory=dict)
    # The module that registers a renderer of your own, as an environment entry's package (None: a built-in renderer).
    package: str | None = None
    # The longest row the critic trains on, in tokens; the critic's server must take rows this long.
    max_tokens: int = 32768
    # A longer trajectory: truncate keeps its first turns, as many as fit, with the value targets of the whole
    # trajectory; drop leaves it out. For critic_lambda < 1 we need values past the cut, so only drop supported.
    overlong_trajectories: Literal["truncate", "drop"] = "truncate"
    # Trajectories per batch, and passes over the training rollouts. An epoch's last batch holds what is left.
    batch_size: int = 64
    num_epochs: int = 1
    # The most steps, a batch each (None: as many as the epochs give).
    max_training_steps: int | None = None
    # The order of the rollouts.
    seed: int = 42
    # Validate, and save the critic, every this many steps, besides at the end (0: only then).
    eval_every: int = 50
    save_every: int = 200
    # Processes that read and render trajectories.
    render_workers: int = 8
    # A module:function taking a Harbor task name and returning task-specific text or None.
    privileged_info: str | None = None

    def __post_init__(self) -> None:
        load_privileged_info(self.privileged_info)
        _check_choice("critic_pretrain.overlong_trajectories", self.overlong_trajectories, ("truncate", "drop"))
        for name in ("max_tokens", "batch_size", "num_epochs", "render_workers"):
            _check_count(f"critic_pretrain.{name}", getattr(self, name), least=1)


@dataclass
class TrainCriticConfig:
    """A training config of ``platoon-critic train``."""

    dataset: DatasetConfig
    # The PPO hook's options: the critic, and its value targets, whose critic_lambda must be set.
    ppo: PPOConfig
    critic_pretrain: CriticPretrainConfig
    # A run writes to ``log_path/<stats.experiment_name>/<stats.trial_name>``.
    log_path: str
    stats: StatsConfig = field(default_factory=lambda: StatsConfig(experiment_name="offline-critic"))

    def __post_init__(self) -> None:
        if not self.ppo.critic.base_model:
            raise ValueError("ppo.critic.base_model: the model the critic starts from, got none")
        if self.ppo.critic_lambda is None:
            raise ValueError("ppo.critic_lambda: GAE's lambda for the value targets (1.0: Monte Carlo), got none")
        if self.ppo.critic_lambda < 1 and self.critic_pretrain.overlong_trajectories != "drop":
            raise ValueError(
                "critic_pretrain.overlong_trajectories: drop under critic_lambda < 1, whose targets need values past "
                "the cut"
            )
