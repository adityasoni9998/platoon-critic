"""The offline critic's training loop, with a stand-in critic: a seeded
order that a resume continues, one critic step per batch without a forward under lambda 1, the validation
metrics, and the critic's request without value clipping."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import CRITIC_URL, FakeCritic, datum
from helpers import config as ppo_config
from platoon.testing import toy_tokenizer
from platoon.utils.config import ConfigError, resolve_config
from tinker_cookbook.renderers.qwen3 import Qwen3InstructRenderer

from platoon_critic.config import CriticConfig
from platoon_critic.critic import CriticRow, TinkerCritic
from platoon_critic.gae import Turn
from platoon_critic.offline import train
from platoon_critic.offline.config import CriticPretrainConfig, DatasetConfig, TrainCriticConfig
from platoon_critic.offline.harbor import Rollout
from platoon_critic.offline.train import (
    CriticPretrainRun,
    last_checkpoint,
    read_rollouts,
    run_directory,
)

CRITIC = {"url": CRITIC_URL, "base_model": "base", "num_minibatches": 1, "value_clip": None}


def settings(tmp_path, ppo=None, dataset=None, **critic_pretrain):
    config = TrainCriticConfig(
        dataset=dataset or DatasetConfig(train_paths=["jobs"]),
        ppo=ppo_config(**{"critic": CRITIC, "critic_lambda": 1.0, **(ppo or {})}),
        critic_pretrain=CriticPretrainConfig(renderer_name="r", batch_size=2, **critic_pretrain),
        log_path=str(tmp_path),
    )
    run_directory(config).mkdir(parents=True, exist_ok=True)
    return config


def rollout(index, task=None, reward=1.0):
    return Rollout(path=f"/{index}", task=task or f"task{index}", reward=reward)


@pytest.fixture(autouse=True)
def rendering(monkeypatch):
    """Each rollout renders as six tokens, two turns; rollout /3 cannot be read."""

    def render(rollout):
        path = rollout.path
        tokens = np.full(6, int(path[1:]), dtype=np.int32)
        return "images or audio" if path == "/3" else (tokens, [Turn(0, 1, 2), Turn(0, 3, 5)])

    original = train._render
    monkeypatch.setattr(train, "_render", render)
    return original


@pytest.mark.parametrize("path", ["missing_module:gold", "json:no_such_function", "json:__name__"])
def test_invalid_privileged_provider_fails_at_config_load(path):
    with pytest.raises(ValueError, match="critic_pretrain.privileged_info"):
        CriticPretrainConfig(renderer_name="r", privileged_info=path)


async def test_worker_looks_up_privileged_info_by_task_name(tmp_path, rendering, monkeypatch):
    config = settings(tmp_path, privileged_info="builtins:str.upper")
    tokenizer = toy_tokenizer()
    renderer = Qwen3InstructRenderer(tokenizer)
    monkeypatch.setattr(train, "_render", rendering)
    monkeypatch.setattr(train, "_renderer", None)
    monkeypatch.setattr(train, "_privileged_info", None)
    monkeypatch.setattr(train, "build_renderer", lambda *_: (tokenizer, renderer))
    monkeypatch.setattr(train.signal, "signal", lambda *_: None)
    train._start_renderer("base", "r", {}, None, config.critic_pretrain.privileged_info)
    steps = [{"source": "user", "message": "Fix."}, {"source": "agent", "message": "Done."}]
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/trajectory.json").write_text(json.dumps({"steps": steps, "agent": {}}))
    with ThreadPoolExecutor(1) as pool:
        [each] = await train.read_trajectories([Rollout(tmp_path, "issue-42", 0.0)], config, pool, {})
    assert "<privileged_information>\nISSUE-42\n" in tokenizer.decode(each.row.datum.model_input.to_ints())


async def test_first_rollout_checks_privileged_lookup_before_connecting(tmp_path, rendering, monkeypatch):
    config = settings(tmp_path)
    monkeypatch.setenv("TINKER_API_KEY", "test")
    monkeypatch.setattr(train, "read_rollouts", lambda _: ([Rollout(tmp_path, "issue-42", 1.0)], []))
    monkeypatch.setattr(train, "render_pool", lambda _: ThreadPoolExecutor(1))
    monkeypatch.setattr(train, "_render", rendering)
    monkeypatch.setattr(train, "_renderer", Qwen3InstructRenderer(toy_tokenizer()))
    monkeypatch.setattr(train, "_privileged_info", {}.__getitem__)
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": "Done."}]}))
    with pytest.raises(KeyError, match="issue-42"):
        await train.train(config)


class Critic(FakeCritic):
    """Records which rollouts each step trained on, and how often values were asked for."""

    def __init__(self):
        super().__init__(0.5)
        self.steps, self.forwards = [], 0

    async def forward(self, datums):
        self.forwards += 1
        return await super().forward(datums)

    async def train(self, rows):
        self.steps.append([row.datum.model_input.to_ints()[0] for row in rows])
        return await super().train(rows)


def stats():
    logged = []
    return SimpleNamespace(
        log=lambda step, metrics, prefix, **_: logged.append((prefix, step, dict(metrics))),
        logged=logged,
        wandb_run_id="w",
    )


async def run(config, rollouts, val=(), start=None):
    critic, logger = Critic(), stats()
    with ThreadPoolExecutor(2) as pool:
        await CriticPretrainRun(config, critic, logger, rollouts, list(val), pool).run(start)
    return critic, logger.logged


async def test_each_epoch_trains_the_rollouts_in_a_new_order_and_a_resume_continues_it(tmp_path):
    rollouts = [rollout(index) for index in range(9)]
    config = settings(tmp_path, num_epochs=2, save_every=3)
    critic, logged = await run(config, rollouts)
    # An epoch is five batches, its last of one rollout; /3 is left out of its batch; no values are needed.
    assert [len(step) for step in critic.steps] == [1, 2, 2, 2, 1, 2, 2, 1, 2, 1] and critic.forwards == 0
    order = sum(critic.steps, [])
    assert sorted(order[:8]) == sorted(order[8:]) == [0, 1, 2, 4, 5, 6, 7, 8] and order[:8] != order[8:]
    assert critic.saved == [f"critic/offline-critic-{step}" for step in (3, 6, 9, 10)]
    assert logged[-1][0] == "train/ppo" and logged[-1][2]["rollouts_skipped"] == 2.0
    assert {"critic_value_loss", "critic_optimizer_steps", "trajectories", "turns"} < set(logged[-1][2])
    assert logged[-1][2]["old_values_mean"] == 0.5 and logged[-1][2]["returns_mean"] == 1.0

    rows = [json.loads(line) for line in (run_directory(config) / "checkpoints.jsonl").read_text().splitlines()]
    assert last_checkpoint(run_directory(config), rollouts) == rows[-1] and rows[0]["step"] == 3
    resumed, _ = await run(config, rollouts, start=rows[0])
    assert resumed.steps == critic.steps[3:]
    with pytest.raises(ConfigError, match="other rollouts"):
        last_checkpoint(run_directory(config), rollouts[1:])


async def test_a_run_validates_before_its_first_step_and_after_its_last(tmp_path):
    config = settings(tmp_path, eval_every=2, max_training_steps=3, save_every=0)
    critic, logged = await run(config, [rollout(index) for index in range(10, 20)], val=[rollout(1), rollout(3)])
    assert [step for prefix, step, _ in logged if prefix == "val/ppo"] == [0, 2, 3]
    assert logged[0][2]["trajectories"] == 1.0 and logged[0][2]["critic_value_loss"] == pytest.approx(0.25)
    assert logged[0][2]["old_values_mean"] == 0.5 and logged[0][2]["truncated"] == 0.0
    assert critic.forwards == 3  # one for each validation, and none for the steps
    assert critic.saved == ["critic/offline-critic-3"] and len(critic.steps) == 3


@pytest.mark.parametrize(
    "paths,labels",
    [
        (["val-claude-3.5", "val-gpt-4o"], ["val-claude-3.5", "val-gpt-4o"]),
        (["claude/val", "gpt/val"], ["path_0", "path_1"]),
        (["val"], []),
    ],
)
@pytest.mark.parametrize("loss", ["mse", "bce", "hl_gauss"])
async def test_validation_metrics_per_path_use_one_forward(tmp_path, monkeypatch, paths, labels, loss):
    config = settings(
        tmp_path,
        ppo={"value_granularity": "token", "whitening": "none", "critic": dict(CRITIC, loss=loss)},
        dataset=DatasetConfig(train_paths=["train"], validation_paths=paths),
    )

    def render(rollout):
        path = rollout.path
        if path.name == "skip":
            return "images or audio"
        n = int(path.name)
        return np.zeros(n + 2, dtype=np.int32), [Turn(0, 1, n + 1)]

    monkeypatch.setattr(train, "_render", render)
    val = [
        Rollout(Path(paths[0]) / "skip", "a", 1.0),
        Rollout(Path(paths[0]) / "1", "b", 1.0),
        Rollout(Path(paths[0]) / "3", "c", 0.0),
        Rollout(Path(paths[-1]) / "4", "b", 1.0),
    ]

    class SplitCritic(Critic):
        async def forward(self, datums):
            predictions = await super().forward(datums)
            for values, prediction in zip(predictions, (1.0, 0.0, 0.0), strict=True):
                values.fill(prediction)
            return predictions

    critic, logger = SplitCritic(), stats()
    with ThreadPoolExecutor(2) as pool:
        run = CriticPretrainRun(config, critic, logger, [], val, pool)
        await run._validate(25, await run._val_trajectories())
    assert critic.forwards == 1
    [(prefix, step, metrics)] = logger.logged
    assert (prefix, step) == ("val/ppo", 25)
    assert metrics["critic_value_loss"] == pytest.approx(4 / 8)
    expected = {f"{label}/critic_value_loss": loss for label, loss in zip(labels, [0.0, 1.0])}
    if labels:
        # The second path has a constant target, so its explained variance is undefined.
        expected[f"{labels[0]}/explained_variance"] = 1.0
    if loss == "bce":
        # Four correct and four incorrect saturated predictions, weighted by token count.
        assert metrics["critic_bce"] == pytest.approx(-np.log(1e-12) / 2)
        if labels:
            expected[f"{labels[0]}/critic_bce"] = 0.0
            expected[f"{labels[1]}/critic_bce"] = pytest.approx(-np.log(1e-12))
    else:
        assert "critic_bce" not in metrics
    assert "critic_hl_gauss" not in metrics
    assert metrics["explained_variance"] == pytest.approx(1 - (4 * 4) / (5 * 3))
    assert {k: v for k, v in metrics.items() if "/" in k} == expected


def test_validation_bce_accepts_soft_targets():
    metrics = train._validation_losses(np.array([0.25]), np.array([0.8]), bce=True)
    assert metrics["critic_bce"] == pytest.approx(-0.25 * np.log(0.8) - 0.75 * np.log(0.2))
    with pytest.raises(ValueError, match="BCE validation"):
        train._validation_losses(np.array([1.5]), np.array([0.8]), bce=True)


async def test_lambda_below_1_asks_for_the_batch_s_values_first(tmp_path):
    config = settings(tmp_path, {"critic_lambda": 0.9}, overlong_trajectories="drop", max_training_steps=2)
    critic, _ = await run(config, [rollout(index) for index in range(10, 20)])
    assert critic.forwards == 2


@pytest.mark.parametrize("beta, forwards", [(0.0, 0), (3.0, 1)])
async def test_offline_bce_scores_the_batch_first_only_for_pac_at_lambda_one(tmp_path, beta, forwards):
    config = settings(tmp_path, {"critic": {**CRITIC, "loss": "bce", "proximal_beta": beta, "epochs": 2}})
    critic, _ = await run(config, [rollout(1), rollout(2)])
    assert critic.forwards == forwards


def test_every_rollout_of_the_validation_paths_is_validated_on(tmp_path, monkeypatch):
    found = {"a": [rollout(1), rollout(2)], "b": [rollout(3, task="task1")], "c": [rollout(4)]}
    monkeypatch.setattr(train, "find_rollouts", lambda paths, key: (sum((found[path] for path in paths), []), {}))
    config = settings(tmp_path, dataset=DatasetConfig(train_paths=["a"], validation_paths=["b", "c"]))
    assert read_rollouts(config) == (found["a"], found["b"] + found["c"])
    assert read_rollouts(settings(tmp_path, dataset=DatasetConfig(train_paths=["a"]))) == (found["a"], [])


class Client:
    """A Tinker training client that answers each row with values of 0.25."""

    def __init__(self):
        self.sent = []

    async def forward_async(self, datums, loss_fn, loss_fn_config=None):
        self.sent.append((datums, loss_fn_config))
        values = [{"values": SimpleNamespace(to_numpy=lambda: np.array([0.25, 0.75]))} for _ in datums]
        return future(SimpleNamespace(loss_fn_outputs=values))

    async def forward_backward_async(self, datums, loss_fn, loss_fn_config=None):
        self.sent.append((datums, loss_fn_config))
        sizes = [len(datum.loss_fn_inputs["returns"].data) for datum in datums]
        values = [{"values": SimpleNamespace(to_numpy=lambda n=n: np.full(n, 0.25))} for n in sizes]
        return future(SimpleNamespace(metrics={"loss:sum": 0.5}, loss_fn_outputs=values))

    async def optim_step_async(self, params):
        return future(SimpleNamespace(metrics={"skipped": 0.0}))


def future(value):
    async def result_async():
        return value

    return SimpleNamespace(result_async=result_async)


@pytest.mark.parametrize("clip", [None, 0.2])
async def test_without_value_clipping_no_old_values_are_sent(clip):
    import tinker
    from tinker import TensorData

    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={"target_tokens": TensorData.from_numpy(np.array([2, 3]))},
    )
    row = CriticRow(datum, np.zeros(2, np.float32), np.float32([0, 1]), np.ones(2, bool))
    client = Client()
    unvalued = CriticRow(datum, np.zeros(2, np.float32), np.zeros(2, np.float32), np.zeros(2, bool))
    critic = TinkerCritic(CriticConfig(url=CRITIC_URL, num_minibatches=1, value_clip=clip), client)
    metrics, values = await critic.train([unvalued, row])
    [([sent], config)] = client.sent
    assert ("values" in sent.loss_fn_inputs) == (clip is not None)
    assert config == (None if clip is None else {"value_clip": 0.2})
    assert [value.tolist() for value in values] == [[0.0, 0.0], [0.25, 0.25]] and metrics["value_loss"] == 0.5
    assert metrics.get("value_clipfrac") == (None if clip is None else 1.0)


@pytest.mark.parametrize(
    "loss,options",
    [
        ("bce", {}),
        ("bce", {"negative_token_id": 15, "positive_token_id": 16}),
        ("hl_gauss", {"vmin": -0.1, "vmax": 1.1}),
        ("hl_gauss", {"vmin": -2.0, "vmax": 2.0, "sigma": 0.1}),
    ],
)
async def test_classification_returns_scalar_values_and_logs_mse_over_trained_positions(loss, options):
    import tinker

    datum = tinker.Datum(model_input=tinker.ModelInput.from_ints([1, 2]), loss_fn_inputs={"target_tokens": [2, 3]})
    row = CriticRow(datum, np.zeros(2, np.float32), np.float32([0, 1]), np.array([False, True]))
    client = Client()
    overrides = options if "sigma" in options else {}
    if "negative_token_id" in options:
        overrides = {"prediction_token_ids": [15, 16]}
    critic = TinkerCritic(CriticConfig(**CRITIC, loss=loss, **overrides), client)
    [scores] = await critic.forward([datum])
    metrics, [values] = await critic.train([row])
    assert scores.tolist() == [0.25, 0.75] and values.tolist() == [0.25, 0.25]
    assert [config for _, config in client.sent] == [{"critic_loss": loss, **options}] * 2
    assert set(client.sent[0][0][0].loss_fn_inputs) == {"target_tokens"}
    assert "values" not in client.sent[1][0][0].loss_fn_inputs
    assert metrics[loss] == 0.5 and metrics["value_loss"] == 0.75**2


@pytest.mark.parametrize("ids", [[], [0], [1, 2, 3], [1, 1], [-1, 0], [True, 2], [0.5, 2], "01"])
def test_invalid_prediction_token_ids(ids):
    with pytest.raises(ValueError, match="prediction_token_ids"):
        CriticConfig(**CRITIC, loss="bce", prediction_token_ids=ids)


@pytest.mark.parametrize("loss", ["mse", "hl_gauss"])
def test_prediction_token_ids_require_bce(loss):
    with pytest.raises(ValueError, match="requires critic.loss: bce"):
        CriticConfig(**CRITIC, loss=loss, prediction_token_ids=[0, 1])


async def test_pac_reuses_targets_across_epochs_and_measures_mse_against_original_returns():
    client = Client()
    critic = TinkerCritic(CriticConfig(**CRITIC, loss="bce", proximal_beta=3, epochs=2), client)
    row = CriticRow(datum([1, 1]), np.float32([0.4, 0.4]), np.float32([0, 1]), np.ones(2, bool))
    metrics, _ = await critic.train([row])
    assert len(client.sent) == metrics["optimizer_steps"] == 2
    for [sent], options in client.sent:
        assert options == {"critic_loss": "bce"}
        assert "values" not in sent.loss_fn_inputs
        np.testing.assert_allclose(sent.loss_fn_inputs["returns"].to_numpy(), [0.3, 0.55])
    np.testing.assert_array_equal(row.returns, [0, 1])
    assert metrics["value_loss"] == (0.25**2 + 0.75**2) / 2


def test_pac_cannot_smooth_an_invalid_return_into_range():
    row = CriticRow(datum([1]), np.float32([0.5]), np.float32([1.5]), np.ones(1, bool))
    with pytest.raises(ValueError, match="BCE returns"):
        row.training_targets(3)


@pytest.mark.parametrize("loss,beta", [("mse", 3), ("hl_gauss", 3), ("bce", -1), ("bce", np.inf), ("bce", np.nan)])
def test_invalid_proximal_beta(loss, beta):
    with pytest.raises(ValueError, match="critic.proximal_beta"):
        CriticConfig(**CRITIC, loss=loss, proximal_beta=beta)


@pytest.mark.parametrize("loss", ["bce", "hl_gauss"])
def test_classification_requires_unclipped_values(loss):
    with pytest.raises(ValueError, match="critic.value_clip"):
        CriticConfig(url=CRITIC_URL, loss=loss)
    with pytest.raises(ValueError, match="critic.loss"):
        CriticConfig(url=CRITIC_URL, loss="bad")


@pytest.mark.parametrize("options", [dict(vmin=1.1), dict(vmax=float("inf")), dict(sigma=0), dict(sigma=float("nan"))])
def test_hl_gauss_invalid_options(options):
    with pytest.raises(ValueError, match="critic"):
        CriticConfig(**CRITIC, loss="hl_gauss", **options)


def test_a_config_file_loads_with_overrides_and_an_unknown_option_is_refused(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text(
        "dataset: {train_paths: [jobs]}\ncritic_pretrain: {renderer_name: qwen3_instruct}\n"
        "log_path: runs\nppo: {critic: {url: http://critic, base_model: base, api_key: secret}, critic_lambda: 1.0}\n"
        "stats: {trial_name: a}\n"
    )
    config = resolve_config(
        path, ["critic_pretrain.batch_size=8", "ppo.critic.learning_rate=1e-5"], TrainCriticConfig
    ).config
    critic = config.ppo.critic
    assert (config.critic_pretrain.batch_size, critic.learning_rate, config.stats.trial_name) == (8, 1e-5, "a")
    with pytest.raises(ConfigError, match="max_token"):
        resolve_config(path, ["critic_pretrain.max_token=8"], TrainCriticConfig)
    path.write_text(path.read_text().replace("log_path: runs\n", ""))
    with pytest.raises(ConfigError, match="log_path"):
        resolve_config(path, [], TrainCriticConfig)
