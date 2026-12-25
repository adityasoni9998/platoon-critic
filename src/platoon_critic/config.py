"""The options of platoon-critic: the PPO hook's (:class:`PPOConfig`: where the critic is and how it trains, and how GAE
turns rewards into advantages) and the tagging estimator's (:class:`TagsOptions`: where an entry's rewards come from).

A training config:

    environments:
      - ...
        credit: platoon_critic:Tags
        credit_options: {reward_mode: turn}
    trainer_options:
      hooks:
        - hook: platoon_critic:PPOHook
          options:
            critic: {url: http://node:10614}
            gamma: 0.99
            actor_lambda: 1.0
            value_granularity: turn
            whitening: turn
            warmup_steps: 1

:func:`parse_config` and :func:`parse_tags_options` refuse an unknown or invalid option, naming it, which stops the run
before anything starts (exit 78).  Every reward is discounted with the one ``gamma``: discounting parts of a reward
with gammas of their own is not built (the module docstring of :mod:`platoon_critic.gae` says why).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Mapping


@dataclass(frozen=True)
class CriticConfig:
    """The PPO hook's ``critic`` option: the critic's Tinker server, which serves a critic and nothing else, and how the
    critic trains on each batch."""

    # The server's base URL.
    url: str
    # The model the critic starts from (None: the run's train.model_name, which the PPO hook reads).
    base_model: str | None = None
    # The server's Tinker API key (None: TINKER_API_KEY).
    api_key: str | None = None
    # Adam's settings for each of the critic's optimizer steps.
    learning_rate: float = 5e-6
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.017
    grad_clip_norm: float = 1.0
    # The critic's optimizer steps on each batch: num_minibatches * epochs.
    num_minibatches: int = 4
    epochs: int = 1
    # How far a value may move from the value the batch was credited with before its loss is clipped (PPO's value
    # clipping). Both classification losses require clipping to be disabled.
    value_clip: float | None = 0.2
    # A saved critic to start from, as its tinker:// path: its weights, with a new optimizer (None: base_model's, with
    # a new value head). A resume restores the run's own critic instead.
    init_from: str | None = None
    # BCE treats the scalar head as a logit and returns a probability for each prefix.
    loss: Literal["mse", "bce", "hl_gauss"] = "mse"
    # HL-Gauss bin edges span [vmin, vmax]. Miles defaults sigma to 0.75 times the bin width.
    vmin: float = -0.1
    vmax: float = 1.1
    sigma: float | None = None
    # PAC's weight on the critic's pre-update predictions when smoothing BCE targets.
    proximal_beta: float = 0.0
    # Ordered [negative, positive] LM vocabulary rows. None uses the separate value head.
    prediction_token_ids: list[int] | None = None

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("critic.url: the critic server's URL, got none")
        _check_choice("critic.loss", self.loss, ("mse", "bce", "hl_gauss"))
        if self.loss != "mse" and self.value_clip is not None:
            raise ValueError(f"critic.loss={self.loss} requires critic.value_clip: null")
        ids = self.prediction_token_ids
        if ids is not None:
            if self.loss != "bce":
                raise ValueError("critic.prediction_token_ids requires critic.loss: bce")
            if (
                not isinstance(ids, list)
                or len(ids) != 2
                or any(type(i) is not int or i < 0 for i in ids)
                or ids[0] == ids[1]
            ):
                raise ValueError("critic.prediction_token_ids requires two distinct nonnegative integers")
        if not math.isfinite(self.proximal_beta) or self.proximal_beta < 0:
            raise ValueError("critic.proximal_beta must be finite and nonnegative")
        if self.proximal_beta > 0 and self.loss != "bce":
            raise ValueError("critic.proximal_beta requires critic.loss: bce")
        if not (math.isfinite(self.vmin) and math.isfinite(self.vmax) and self.vmin < self.vmax):
            raise ValueError("critic.vmin and critic.vmax must be finite, with vmin < vmax")
        if self.sigma is not None and (not math.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("critic.sigma must be positive and finite or null")
        for name in ("learning_rate", "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm", "value_clip"):
            value = getattr(self, name)
            if name == "value_clip" and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"critic.{name}: a finite number of at least 0, got {value}")
        for name in ("beta1", "beta2"):
            if not getattr(self, name) < 1:
                raise ValueError(f"critic.{name}: a number in [0, 1), got {getattr(self, name)}")
        for name in ("num_minibatches", "epochs"):
            _check_count(f"critic.{name}", getattr(self, name), least=1)

    def adam(self) -> dict[str, float]:
        """Adam's settings, as ``tinker.AdamParams`` takes them."""

        keys = ("learning_rate", "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm")
        return {key: getattr(self, key) for key in keys}


@dataclass(frozen=True)
class PPOConfig:
    """The options of ``platoon_critic:PPOHook`` (``trainer_options.hooks[].options``)."""

    critic: CriticConfig
    # The discount, applied once per decision: per action token under a token critic, per turn under a turn critic.
    gamma: float = 1.0
    # GAE's lambda for the actor's advantages. Under length_adaptive, each trajectory's has its own lambda instead:
    # 1 - 1 / (lambda_alpha * L), clipped to [0, 1], where L is its number of decisions (VAPO).
    actor_lambda: float = 1.0
    lambda_schedule: Literal["constant", "length_adaptive"] = "constant"
    # Required under length_adaptive, and refused otherwise. Scale it to what L counts: VAPO's 0.05 is for tokens
    # (L ~ 5000 gives lambda ~ 0.996); under a turn critic, L ~ 30 turns needs about 2 for lambda ~ 0.98, where 0.05
    # would give 0.
    lambda_alpha: float | None = None
    # GAE's lambda for the critic's value targets, decoupled from the actor's (any value in [0, 1]; VAPO uses 1.0,
    # Monte Carlo targets). None: critic and actor share the same lambda in GAE.
    critic_lambda: float | None = None
    # What the critic values: every action token (token), or each turn once, at its first action token (turn).
    value_granularity: Literal["token", "turn"] = "turn"
    # Whiten the advantages over the batch: over its action tokens, over its turns (a turn critic only), or not.
    whitening: Literal["token", "turn", "none"] = "turn"
    # The run's first steps train the critic alone: their advantages are 0, so the actor's step takes no update and
    # publishes nothing. Counted in the run's steps, so a resume does not repeat them.
    warmup_steps: int = 0

    def __post_init__(self) -> None:
        _check_choice("lambda_schedule", self.lambda_schedule, ("constant", "length_adaptive"))
        _check_choice("value_granularity", self.value_granularity, ("token", "turn"))
        _check_choice("whitening", self.whitening, ("token", "turn", "none"))
        for name in ("gamma", "actor_lambda"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}: a number in [0, 1], got {value}")
        if self.critic_lambda is not None and not 0.0 <= self.critic_lambda <= 1.0:
            raise ValueError(f"critic_lambda: a number in [0, 1], or null for actor_lambda, got {self.critic_lambda}")
        if self.lambda_schedule == "length_adaptive":
            if self.lambda_alpha is None or not (math.isfinite(self.lambda_alpha) and self.lambda_alpha > 0):
                unit = "action tokens" if self.value_granularity == "token" else "turns"
                raise ValueError(
                    f"lambda_alpha: a number above 0 under length_adaptive, got {self.lambda_alpha}; L counts "
                    f"{unit} here (value_granularity: {self.value_granularity}), so scale it to that"
                )
        elif self.lambda_alpha is not None:
            raise ValueError("lambda_alpha: only used with lambda_schedule: length_adaptive; drop it, or set that")
        if self.value_granularity == "token" and self.whitening == "turn":
            raise ValueError(
                "whitening: turn needs value_granularity: turn (a token critic has no turn values); use token or none"
            )
        _check_count("warmup_steps", self.warmup_steps, least=0)

    def as_dict(self) -> dict[str, Any]:
        """The options as plain data."""

        return asdict(self)


@dataclass(frozen=True)
class TagsOptions:
    """``credit_options`` under ``credit: platoon_critic:Tags``."""

    # Where a trajectory's rewards come from. terminal: its processed reward, on its last turn. turn: the rewards its
    # spans name (platoon's misc["spans"], each {"calls": [completion_id, ...], "reward": r}), each on the span's last
    # call; a trajectory that names no spans falls back to its terminal reward.
    reward_mode: Literal["terminal", "turn"] = "terminal"

    def __post_init__(self) -> None:
        if self.reward_mode not in ("terminal", "turn"):
            raise ValueError(f"reward_mode: terminal or turn, got {self.reward_mode!r}")


def parse_tags_options(values: Mapping[str, Any] | None) -> TagsOptions:
    """``credit_options`` as :class:`TagsOptions`, the tagging estimator's options schema; a ``ValueError`` names an
    unknown or invalid option."""

    values = dict(values or {})
    _refuse_unknown(values, TagsOptions, "")
    return TagsOptions(**values)


def parse_config(values: Mapping[str, Any] | None) -> PPOConfig:
    """The PPO hook's options as a :class:`PPOConfig`.  A ``ValueError`` names the option for anything unknown or
    invalid, which stops the run as it builds the hook."""

    values = dict(values or {})
    critic = values.pop("critic", None)
    if not isinstance(critic, Mapping):
        raise ValueError(f"critic: a mapping with at least url, the critic server's, got {critic!r}")
    _refuse_unknown(critic, CriticConfig, "critic.")
    _refuse_unknown(values, PPOConfig, "")
    return PPOConfig(critic=CriticConfig(**critic), **values)


def _check_choice(name: str, value: Any, choices: tuple[str, ...]) -> None:
    """Refuse a value ``name`` does not take: a dataclass does not check its ``Literal`` fields, and the code reading
    one would treat a misspelt value as one of the others."""

    if value not in choices:
        raise ValueError(f"{name}: one of {', '.join(choices)}, got {value!r}")


def _check_count(name: str, value: Any, least: int) -> None:
    """Refuse a count that is not a whole number of at least ``least``."""

    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name}: a whole number of at least {least}, got {value!r}")


def _refuse_unknown(values: Mapping[str, Any], cls: type, prefix: str) -> None:
    """Refuse options ``cls`` does not have, naming them (a misspelt option would otherwise be ignored)."""

    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown option(s) {', '.join(prefix + k for k in unknown)}; known: {sorted(known)}")
