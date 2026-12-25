"""The critic: a client of a Tinker server that serves a critic and nothing else (the PPO hook's ``critic.url``).

Such a server (miles' ``serve_tinker.py --tinker-model-role critic``, for one) trains a full-finetuned model with a
value head on GPUs of its own, and serves no policy: a model created there is the critic, so the Tinker SDK's own
``create_lora_training_client`` creates it.  Like platoon with the policy's server, the critic trusts ``critic.url``
to name such a server.  A server that serves one critic refuses a new run's until the session of the run before
expires (miles-tinker's lease is ten minutes), so :meth:`TinkerCritic.connect` asks again after each refusal, for up
to :data:`CREATE_TIMEOUT_S`, as platoon asks for the policy's training client.  The critic's forward gives a value
per target token of each row (``loss_fn_outputs[i]["values"]``), and its loss is the server's ``ppo`` loss for
critics, with inputs ``values`` (the values the batch was credited with), ``returns`` (the targets) and ``weights``,
and the option ``value_clip``. Without clipping neither old values nor the clip radius is sent. With ``loss: bce``
the server trains on logits and returns probabilities for both scoring and training. With ``loss: hl_gauss`` it
returns the expected value of the categorical head and computes the histogram loss on the server.

A training round (:meth:`TinkerCritic.train`) splits the batch's rows into ``num_minibatches`` contiguous minibatches,
the remainder in the last, and takes ``epochs`` passes over them: one forward_backward and one optimizer step for
each, all submitted before any result is awaited, since the server applies one model's commands in order.  Each
minibatch weighs its value positions equally (1 / their number).  A non-finite loss, or an optimizer step the server
skipped for a non-finite gradient, raises, which fails the batch's groups.

:func:`forward_blocking` serves a caller that cannot await, the PPO transform (a platoon batch transform is
synchronous): it runs the critic's own async forward on a thread of its own and waits for it there, which blocks the
caller's event loop for the forward's duration, but never calls the Tinker SDK's synchronous methods from inside an
event loop.  A caller that can await calls :meth:`Critic.forward` instead.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol

import numpy as np
import tinker
from numpy.typing import NDArray
from tinker import TensorData

from platoon_critic.config import CriticConfig

logger = logging.getLogger(__name__)

# How long the critic asks its server for the critic before it gives up, and the waits between two asks: the first,
# doubled after each refusal up to the longest.  platoon asks for the policy's training client the same way.
CREATE_TIMEOUT_S = 20 * 60.0
CREATE_FIRST_WAIT_S = 5.0
CREATE_LONGEST_WAIT_S = 60.0
# The server's answers that asking again cannot change: a key it does not take, a permission it does not give, a
# model it does not have, a request it cannot read.
_FINAL_REFUSALS = frozenset({401, 403, 404, 422})


@dataclass
class CriticRow:
    """One row the critic trains on: its datum (the model input and target tokens), the values it was credited with,
    its value targets, and which of its positions the critic regresses; the arrays are aligned to its target tokens."""

    datum: tinker.Datum
    old_values: NDArray[np.float32]
    returns: NDArray[np.float32]
    critic_mask: NDArray[np.bool_]

    def training_targets(self, beta: float) -> NDArray[np.float32]:
        """PAC smooths BCE targets once per round. Keep the original returns for metrics."""
        if beta == 0:
            return self.returns
        # Check before smoothing, which could hide an out-of-range return from the server.
        if not np.all((self.returns >= 0) & (self.returns <= 1)):
            raise ValueError("PAC requires BCE returns in [0, 1]")
        weight = 1 / (1 + beta)
        return weight * self.returns + (1 - weight) * self.old_values


class Critic(Protocol):
    """What the PPO hook and the batch transform use of a critic: :class:`TinkerCritic`, or a test's stand-in."""

    async def forward(self, datums: list[tinker.Datum]) -> list[NDArray[np.float32]]: ...

    async def train(self, rows: list[CriticRow]) -> tuple[dict[str, float], list[NDArray[np.float32]]]: ...

    async def save(self, name: str) -> str: ...

    async def load(self, path: str) -> None: ...

    async def load_weights(self, path: str) -> None: ...


def forward_blocking(critic: Critic, datums: list[tinker.Datum]) -> list[NDArray[np.float32]]:
    """``critic.forward(datums)``, awaited on a thread with an event loop of its own, for a caller that cannot await
    (the module's docstring)."""

    with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="platoon-critic") as pool:
        return pool.submit(asyncio.run, critic.forward(datums)).result()


def forward_datum(datum: tinker.Datum) -> tinker.Datum:
    """The critic's input for ``datum``, a row the actor trains on: its model input and target tokens, without the
    actor's loss inputs."""

    return tinker.Datum(
        model_input=datum.model_input, loss_fn_inputs={"target_tokens": datum.loss_fn_inputs["target_tokens"]}
    )


def minibatches(rows: list[CriticRow], count: int) -> list[list[CriticRow]]:
    """``rows`` in ``count`` contiguous minibatches (at most one per row), the remainder in the last."""

    count = max(1, min(count, len(rows)))
    size = len(rows) // count
    out = [rows[i * size : (i + 1) * size] for i in range(count - 1)]
    out.append(rows[(count - 1) * size :])
    return out


class TinkerCritic:
    """The critic on its Tinker server (the module's docstring)."""

    def __init__(self, config: CriticConfig, client: tinker.TrainingClient) -> None:
        self.config = config
        self.client = client
        self.loss_options: dict[str, float | str] | None = None
        if config.loss == "bce":
            self.loss_options = {"critic_loss": "bce"}
            if config.prediction_token_ids is not None:
                negative, positive = config.prediction_token_ids
                self.loss_options.update(negative_token_id=negative, positive_token_id=positive)
        elif config.loss == "hl_gauss":
            self.loss_options = {"critic_loss": "hl_gauss", "vmin": config.vmin, "vmax": config.vmax}
            if config.sigma is not None:
                self.loss_options["sigma"] = config.sigma

    @classmethod
    async def connect(cls, config: CriticConfig, base_model: str) -> TinkerCritic:
        """A new critic of ``base_model`` on the server ``config.url`` names, asked for again after each refusal
        (:func:`create_client`)."""

        api_key = config.api_key or os.environ.get("TINKER_API_KEY")
        service = tinker.ServiceClient(base_url=config.url, api_key=api_key)
        client = await create_client(lambda: service.create_lora_training_client_async(base_model, rank=0))
        logger.info("platoon_critic: a critic of %s on %s", base_model, config.url)
        return cls(config, client)

    async def forward(self, datums: list[tinker.Datum]) -> list[NDArray[np.float32]]:
        """The critic's values of each of ``datums``, one per target token."""

        future = await self.client.forward_async(
            [forward_datum(d) for d in datums], loss_fn="ppo", loss_fn_config=self.loss_options
        )
        result = await future.result_async()
        return [np.asarray(out["values"].to_numpy(), dtype=np.float32) for out in result.loss_fn_outputs]

    async def train(self, rows: list[CriticRow]) -> tuple[dict[str, float], list[NDArray[np.float32]]]:
        """One training round on ``rows`` (the module's docstring): its metrics, and each row's values as the round
        first trained on it, from before its minibatch's update.  The metrics: the mean value loss, the share of value
        positions whose value moved further than ``value_clip`` (clipped; none without clipping), the server's
        optimizer metrics averaged over the round, and how many optimizer steps it took.  Rows with no value position
        are left out, and keep their old values."""

        given, rows = rows, [row for row in rows if row.critic_mask.any()]
        if not rows:
            return {}, [row.old_values for row in given]
        config = self.config
        clip = config.value_clip
        prepared = []  # each minibatch's datums, built once and sent on every epoch
        for batch in minibatches(rows, config.num_minibatches):
            scale = np.float32(1.0 / (sum(int(r.critic_mask.sum()) for r in batch) + 1e-8))  # a mean over positions
            datums = [
                tinker.Datum(
                    model_input=row.datum.model_input,
                    loss_fn_inputs={
                        "target_tokens": row.datum.loss_fn_inputs["target_tokens"],
                        **({} if clip is None else {"values": TensorData.from_numpy(row.old_values)}),
                        "returns": TensorData.from_numpy(row.training_targets(config.proximal_beta)),
                        "weights": TensorData.from_numpy(row.critic_mask.astype(np.float32) * scale),
                    },
                )
                for row in batch
            ]
            prepared.append((batch, datums))
        submitted = []
        for batch, datums in prepared * config.epochs:
            backward = await self.client.forward_backward_async(
                datums, loss_fn="ppo", loss_fn_config=self.loss_options if clip is None else {"value_clip": clip}
            )
            optim = await self.client.optim_step_async(tinker.AdamParams(**config.adam()))
            submitted.append((batch, backward, optim))  # awaited below, once every update is submitted

        losses, clipped, values, optim_metrics = [], [], [], {}
        squared_error, positions = 0.0, 0
        for batch, backward, optim in submitted:
            result = await backward.result_async()
            loss = result.metrics["loss:sum"]
            if not math.isfinite(loss):
                raise ValueError(
                    f"platoon_critic: the critic's loss is not finite ({loss}); its values or targets diverged"
                )
            losses.append(loss)
            for row, out in zip(batch, result.loss_fn_outputs, strict=True):
                value = np.asarray(out["values"].to_numpy(), dtype=np.float32)
                values.append(value)
                if config.loss != "mse":
                    errors = (value - row.returns)[row.critic_mask]
                    squared_error += float(np.square(errors).sum(dtype=np.float64))
                    positions += errors.size
                if clip is not None:
                    clipped.append(np.abs(value - row.old_values)[row.critic_mask] > clip)
            metrics = (await optim.result_async()).metrics or {}
            if metrics.get("skipped"):
                raise RuntimeError(
                    "platoon_critic: the critic's server skipped an optimizer step for a non-finite gradient; "
                    "resume from the last checkpoint, with a lower critic.learning_rate or critic.grad_clip_norm"
                )
            for key, value in metrics.items():
                optim_metrics.setdefault(key, []).append(float(value))
        mean_loss = float(np.mean(losses))
        if config.loss != "mse":
            out = {"value_loss": squared_error / positions, config.loss: mean_loss}
        else:
            out = {"value_loss": mean_loss}
        if clip is not None:
            out["value_clipfrac"] = float(np.concatenate(clipped).mean())
        out.update({f"optim_{key}": float(np.mean(steps)) for key, steps in optim_metrics.items()})
        out["optimizer_steps"] = float(len(submitted))
        first = iter(values)  # the first epoch's come first, in the rows' order
        return out, [next(first) if row.critic_mask.any() else row.old_values for row in given]

    async def save(self, name: str) -> str:
        """Save the critic's weights and optimizer state as ``name``; the saved state's ``tinker://`` path."""

        future = await self.client.save_state_async(name)
        return (await future.result_async()).path

    async def load(self, path: str) -> None:
        """Load the weights and optimizer state saved at ``path``."""

        future = await self.client.load_state_with_optimizer_async(path)
        await future.result_async()

    async def load_weights(self, path: str) -> None:
        """Load the weights saved at ``path``, the optimizer starting anew."""

        future = await self.client.load_state_async(path)
        await future.result_async()


async def create_client(create: Callable[[], Awaitable[tinker.TrainingClient]]) -> tinker.TrainingClient:
    """The critic ``create`` asks its server for, asked again after each refusal that asking again may change
    (:func:`_refusal`), for up to :data:`CREATE_TIMEOUT_S`, each refusal logged; any other error is raised at once."""

    first = time.monotonic()
    wait = CREATE_FIRST_WAIT_S
    attempt = 0
    while True:
        attempt += 1
        try:
            return await create()
        except Exception as error:
            waited = time.monotonic() - first
            left = CREATE_TIMEOUT_S - waited
            if not _refusal(error) or left <= 0:
                raise
            pause = min(wait, left)
            logger.warning(
                "platoon_critic: the critic's server refused the critic (attempt %d, %.0fs after the first): %s; "
                "asking again in %.0fs, for up to %.0fs more",
                attempt,
                waited,
                error,
                pause,
                left,
            )
            await asyncio.sleep(pause)
            wait = min(wait * 2, CREATE_LONGEST_WAIT_S)


def _refusal(error: BaseException) -> bool:
    """Whether ``error`` is the critic's server refusing the critic (or not answering) in a way that asking again may
    change: any Tinker error, a lost connection or a timeout, but not one of :data:`_FINAL_REFUSALS`.  The Tinker SDK
    raises a ``ValueError`` for a request whose result it could not retrieve, with the server's answer as its cause."""

    if isinstance(error, ValueError) and isinstance(error.__cause__, tinker.TinkerError):
        error = error.__cause__
    if isinstance(error, tinker.APIStatusError):
        return error.status_code not in _FINAL_REFUSALS
    return isinstance(error, (tinker.TinkerError, ConnectionError, TimeoutError))
