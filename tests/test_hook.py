"""``platoon_critic:PPOHook`` refuses a config the transform cannot serve (another trainer, several minibatches or
microbatches, the stale filter by datum, no entry tagged for PPO, and for a tagged entry error filtering, subagent
sampling and a group admission other than all) and parses its options; adds the PPO transform to the
trainer's batch transforms; connects to the critic at launch and restores the one a resume starts from, and stops the
run when it cannot or when a checkpoint past step 0 names no critic; saves the critic with each full checkpoint after
its round."""

import asyncio
from types import SimpleNamespace

import pytest
from helpers import CRITIC_URL, FakeCritic, config, entry, run_config, step_end
from platoon.train.trainer.hooks import is_critical
from platoon.utils.config import ConfigError

from platoon_critic.critic import TinkerCritic
from platoon_critic.hook import PPOHook, config_problems
from platoon_critic.transform import PPOTransform


@pytest.fixture(autouse=True)
def fake_server(monkeypatch):
    """The hook connects to a FakeCritic, not to a server."""

    async def connect(config, base_model):
        return FakeCritic()

    monkeypatch.setattr(TinkerCritic, "connect", connect)


def built(**train):
    run = SimpleNamespace(config=run_config(**train), trainer=SimpleNamespace(batch_transforms=[]))
    return PPOHook.from_run(run, {"critic": {"url": CRITIC_URL}, "warmup_steps": 2}), run


def test_the_hook_adds_the_ppo_transform_and_parses_its_options():
    hook, run = built()
    [transform] = run.trainer.batch_transforms
    assert isinstance(transform, PPOTransform) and transform.hook is hook
    assert hook.config.warmup_steps == 2 and hook.base_model == "base"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"num_microbatches": 4}, "num_microbatches"),
        ({"num_minibatches": 2}, "num_minibatches"),
        ({"stale_filter": "datum"}, "stale_filter"),
    ],
)
def test_a_config_the_transform_cannot_serve_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        built(**change)


def test_another_trainer_and_no_tagged_entry_are_refused():
    config_ = run_config()
    config_.trainer, config_.environments = "sft", [entry(None)]
    problems = " ".join(config_problems(config_))
    assert "trainer: rl" in problems and "platoon_critic:Tags" in problems


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: setattr(c.train.workflow_config, "filter_errors", True), "filter_errors"),
        (lambda c: setattr(c.environments[0], "workflow_config", {"filter_errors": True}), "filter_errors"),
        (lambda c: setattr(c.environments[0], "workflow_kwargs", {"filter_errors": True}), "filter_errors"),
        (
            lambda c: setattr(c.environments[0], "workflow_config", {"subagent_datum_keep_probability": 0.5}),
            "subagent_datum_keep_probability",
        ),
        (lambda c: setattr(c.train, "group_admission", "informative"), "group_admission"),
        (lambda c: setattr(c.environments[0], "group_admission", "informative"), "group_admission"),
    ],
)
def test_what_changes_a_tagged_entry_s_rows_before_ppo_credits_them_is_refused(change, message):
    config_ = run_config()
    change(config_)
    assert message in " ".join(config_problems(config_))


def test_an_entry_may_turn_error_filtering_off_for_its_own_groups():
    config_ = run_config()
    config_.train.workflow_config.filter_errors = True
    config_.environments[0].workflow_config = {"filter_errors": False}
    assert config_problems(config_) == []


def started(step, state, record=True):
    """The start of a run at ``step``, from a checkpoint whose ``loop_state`` is ``state`` (or a fresh run)."""

    return SimpleNamespace(record=SimpleNamespace(name=f"{step:06d}") if record else None, step=step, loop_state=state)


def test_unknown_options_are_refused():
    run = SimpleNamespace(config=run_config(), trainer=SimpleNamespace(batch_transforms=[]))
    with pytest.raises(ValueError, match="unknown option"):
        PPOHook.from_run(run, {"critic": {"url": CRITIC_URL}, "gama": 0.9})


async def test_launch_connects_and_a_resume_restores_the_critic_it_saved():
    hook = PPOHook(config(), "base")
    hook.resume(started(50, {"platoon_critic": {"critic_path": "critic/x"}}))
    await hook.published(step_end(kind="launch"))
    assert isinstance(hook.critic, FakeCritic) and hook.critic.loaded == ["critic/x"]


@pytest.mark.parametrize("state", [{}, {"platoon_critic": {}}, {"platoon_critic": {"critic_path": ""}}])
def test_a_resume_past_step_0_without_a_saved_critic_is_refused(state):
    with pytest.raises(ConfigError, match="000050, at step 50, names no critic"):
        PPOHook(config(), "base").resume(started(50, state))


@pytest.mark.parametrize("start", [started(0, {}, record=False), started(0, {"platoon_critic": {}})])
async def test_a_fresh_run_and_a_resume_from_its_launch_checkpoint_start_a_new_critic(start):
    hook = PPOHook(config(), "base")
    hook.resume(start)
    await hook.published(step_end(kind="launch"))
    assert isinstance(hook.critic, FakeCritic) and hook.critic.loaded == []


async def test_a_new_run_s_critic_starts_from_saved_weights_and_a_resumed_one_from_its_own():
    options = config(critic={"url": CRITIC_URL, "init_from": "tinker://offline"})
    for state, loaded in (({}, ["weights of tinker://offline"]), ({"critic_path": "critic/x"}, ["critic/x"])):
        hook = PPOHook(options, "base")
        hook.resume(started(50 if state else 0, {"platoon_critic": state}))
        await hook.published(step_end(kind="launch"))
        assert hook.critic.loaded == loaded


@pytest.mark.parametrize("fails", ["connect", "load"])
async def test_a_critic_that_does_not_connect_or_restore_stops_the_run_at_launch(monkeypatch, fails):
    async def refuse(*args):
        raise RuntimeError("no critic there")

    monkeypatch.setattr(TinkerCritic if fails == "connect" else FakeCritic, fails, refuse)
    hook = PPOHook(config(), "base")
    hook.resume(started(50, {"platoon_critic": {"critic_path": "critic/x"}}))
    with pytest.raises(RuntimeError, match="no critic there"):
        await hook.published(step_end(kind="launch"))
    assert is_critical(hook) and hook.critic is None  # platoon lets a critical hook's error stop the run


async def test_a_checkpoint_saves_the_critic_after_its_round():
    hook = PPOHook(config(), "base")
    await hook.published(step_end(kind="launch"))

    async def round_():
        return {"value_loss": 0.1}, []

    hook.start_critic_round(asyncio.ensure_future(round_()))
    saved = await hook.checkpoint_state("000005")
    assert saved == {"platoon_critic": {"critic_path": "critic/ppo-critic-000005"}}


async def test_before_launch_a_checkpoint_saves_no_critic():
    assert await PPOHook(config(), "base").checkpoint_state("000000") == {"platoon_critic": {}}


async def test_a_resume_s_launch_checkpoint_keeps_the_critic_it_resumes_from():
    hook = PPOHook(config(), "base")
    hook.resume(started(100, {"platoon_critic": {"critic_path": "critic/x"}}))
    assert await hook.checkpoint_state("recovery-000100") == {"platoon_critic": {"critic_path": "critic/x"}}


def test_hook_accepts_a_config_loaded_by_platoon(monkeypatch, tmp_path):
    from platoon.train.config_defs import PlatoonTinkerRLTrainerConfig
    from platoon.utils.config import load_config

    monkeypatch.setenv("TINKER_API_KEY", "x")
    path = tmp_path / "train.yaml"
    path.write_text(
        """
environments:
  - service: test
    harness: platoon-react
    credit: platoon_critic:Tags
    workflow_kwargs: {filter_errors: false}
train:
  model_name: base
  renderer_name: qwen3_instruct
  workflow_config: {group_size: 1}
trainer_options:
  hooks:
    - hook: platoon_critic:PPOHook
      options: {critic: {url: http://critic}, warmup_steps: 1}
log_path: runs
"""
    )
    loaded, _ = load_config(["--config", str(path)], config_class=PlatoonTinkerRLTrainerConfig)
    assert config_problems(loaded) == []
    [spec] = loaded.trainer_options["hooks"]  # the raw mapping; the run parses it as it builds the hook
    assert spec["hook"] == "platoon_critic:PPOHook" and spec["options"]["warmup_steps"] == 1
