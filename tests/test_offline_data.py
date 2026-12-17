"""The offline critic's data: the rollouts of a directory, with those left out counted by the reason; an ATIF
trajectory as chat messages; and its rendering, which gives the tokens and turns of an online rollout of the same
conversation, its value targets, and the cut of an overlong one."""

import json

import numpy as np
import pytest
from helpers import CRITIC_URL
from helpers import config as ppo_config
from platoon.gateway.core import ChatRequest
from platoon.testing import ScriptedPolicy, make_gateway, toy_tokenizer
from tinker_cookbook.renderers.qwen3 import Qwen3InstructRenderer, Qwen3Renderer

from platoon_critic.gae import Turn, compute_batch
from platoon_critic.offline.atif import Unreadable, conversation
from platoon_critic.offline.config import CriticPretrainConfig, DatasetConfig, TrainCriticConfig
from platoon_critic.offline.harbor import Rollout, find_rollouts
from platoon_critic.offline.render import build_critic_trajectory, render, value_targets

CRITIC = {"url": CRITIC_URL, "base_model": "base", "num_minibatches": 1, "value_clip": None}
TOOL = {"type": "function", "function": {"name": "bash", "description": "Run.", "parameters": {"type": "object"}}}


def result(**changes):
    return {
        "id": "rollout-id",
        "task_name": "org/task",
        "source": "swe",
        "agent_info": {"name": "openhands", "version": "1", "model_info": {"name": "qwen3-coder"}},
        "verifier_result": {"rewards": {"reward": 1.0, "other": 0.5}},
        "reward_valid": True,
        **changes,
    }


def write_rollout(directory, name, result_, files=("trajectory.json",)):
    (directory / name / "agent").mkdir(parents=True)
    if result_ is not None:
        (directory / name / "result.json").write_text(json.dumps(result_))
    for file in files:
        (directory / name / "agent" / file).write_text("{}")


def settings(ppo=None, **critic_pretrain):
    return TrainCriticConfig(
        dataset=DatasetConfig(train_paths=["jobs"]),
        ppo=ppo_config(**{"critic": CRITIC, "critic_lambda": 1.0, **(ppo or {})}),
        critic_pretrain=CriticPretrainConfig(renderer_name="qwen3_instruct", **critic_pretrain),
        log_path="runs",
    )


def test_the_rollouts_with_an_outcome_are_found_and_the_others_counted(tmp_path):
    write_rollout(tmp_path, "kept", result())
    write_rollout(tmp_path, "timed-out", result(exception_info={"exception_type": "AgentTimeoutError"}))
    write_rollout(tmp_path, "crashed", None)
    write_rollout(tmp_path, "unscored", result(verifier_result=None))
    write_rollout(tmp_path, "other-key", result(verifier_result={"rewards": {"other": 1}}))
    write_rollout(tmp_path, "invalid", result(reward_valid=False))
    write_rollout(tmp_path, "silent", result(), files=())
    (tmp_path / "result.json").write_text(json.dumps({"stats": {}}))  # the directory's own, as Harbor writes a job's

    rollouts, skipped = find_rollouts([tmp_path])
    assert [each.path.name for each in rollouts] == ["kept", "timed-out"]
    assert (rollouts[0].task, rollouts[0].reward) == ("org/task", 1.0)
    assert skipped == {"no reward named reward": 2, "a reward marked invalid": 1, "no trajectory": 1}
    assert find_rollouts([tmp_path], reward_key="other")[0][0].reward == 0.5


def test_a_path_without_rollouts_is_refused(tmp_path):
    for path in (tmp_path, tmp_path / "missing"):
        with pytest.raises(ValueError, match="no rollout to train on"):
            find_rollouts([path])


def call(number, command):
    return {"tool_call_id": f"c{number}", "function_name": "bash", "arguments": {"command": command}}


def observed(*results):
    return {"results": [{"source_call_id": f"c{number}", "content": text} for number, text in results]}


STEPS = [
    {"source": "system", "message": "You fix bugs."},
    {"source": "user", "message": "Fix é."},
    {"source": "agent", "message": "Look. ", "tool_calls": [call(1, "ls")], "observation": observed((1, "a.py"))},
    {
        "source": "agent",
        "message": "",
        "tool_calls": [call(2, "cat a.py"), call(3, "rg é")],
        "observation": observed((2, "x = 1"), (3, "none")),
    },
    {"source": "agent", "message": "Done."},
]


def atif(steps=STEPS, **changes):
    agent = {"name": "a", "version": "1", "tool_definitions": [TOOL]}
    return {"schema_version": "ATIF-v1.8", "trajectory_id": "t", "agent": agent, "steps": steps, **changes}


def test_steps_are_messages_and_the_critic_values_the_model_s_own_calls():
    steps = [dict(step) for step in STEPS]
    steps[2]["is_copied_context"] = True
    steps[4]["llm_call_count"] = 0
    read = conversation(atif(steps))
    roles = ["system", "user", "assistant", "tool", "assistant", "tool", "tool", "assistant"]
    assert [message["role"] for message in read.messages] == roles
    assert [role for role, valued in zip(roles, read.valued) if valued] == ["assistant"] and read.valued[4]
    assert read.messages[4]["tool_calls"][1]["function"] == {"name": "bash", "arguments": '{"command": "rg é"}'}
    assert read.messages[6] == {"role": "tool", "tool_call_id": "c3", "content": "none"}
    assert read.tools == [TOOL]


def test_an_observation_without_tool_calls_is_the_user_s():
    steps = [*STEPS[:2], {"source": "agent", "message": "ls", "observation": {"results": [{"content": "a.py"}]}}]
    assert conversation(atif(steps)).messages[-1] == {"role": "user", "content": "a.py"}


@pytest.mark.parametrize(
    "document, reason",
    [
        (atif(continued_trajectory_ref="trajectory.cont-1.json"), "continued"),
        (atif(subagent_trajectories=[atif()]), "subagents"),
        (atif([{"source": "user", "message": [{"type": "image", "source": {}}]}]), "images"),
        (atif(STEPS[:2]), "no model call"),
    ],
)
def test_what_has_no_faithful_reading_is_left_out_with_its_reason(document, reason):
    with pytest.raises(Unreadable, match=reason):
        conversation(document)


def rendered_by(renderer, steps=STEPS):
    return render(renderer, conversation(atif(steps)))


def renderer():
    return Qwen3InstructRenderer(toy_tokenizer())


@pytest.mark.parametrize("tools", [True, False])
def test_privileged_info_only_extends_the_task_prompt_and_counts_toward_the_budget(tools):
    steps = [
        {"source": "user", "message": "Task"},
        {"source": "agent", "message": "Action"},
        {"source": "user", "message": "Observation"},
        {"source": "agent", "message": "Answer"},
    ]
    document = atif([STEPS[0], *steps]) if tools else atif(steps, agent={})
    read = conversation(document)
    original, original_turns = render(renderer(), read)
    tokens, turns = render(renderer(), read, "Gold diff")
    text = toy_tokenizer().decode(tokens.tolist())
    assert "Task\n\n<privileged_information>\nGold diff\n</privileged_information><|im_end|>" in text
    assert text.count("Gold diff") == 1 and "Observation<|im_end|>" in text
    assert np.array_equal(render(renderer(), read, None)[0], original)
    assert len(tokens) > len(original) and len(turns) == len(original_turns) == 2
    for before, after in zip(original_turns, turns, strict=True):
        assert np.array_equal(original[before.start + 1 : before.end + 1], tokens[after.start + 1 : after.end + 1])
    config = settings({"value_granularity": "token", "whitening": "none"}, max_tokens=turns[1].end)
    each = build_critic_trajectory(ROLLOUT, tokens, turns, config)
    assert each.truncated and len(each.turns) == 1
    assert np.flatnonzero(each.row.critic_mask).tolist() == list(range(turns[0].start, turns[0].end))
    assert np.all(each.row.returns[each.row.critic_mask] == ROLLOUT.reward)


def test_privileged_info_cannot_go_into_an_observation():
    read = conversation(atif([STEPS[-1], STEPS[1], STEPS[-1]]))
    with pytest.raises(ValueError, match="user prompt"):
        render(renderer(), read, "Gold diff")


async def test_a_trajectory_renders_to_the_tokens_and_turns_of_an_online_rollout():
    """The same conversation through platoon's gateway, a scripted policy sampling what the trajectory records."""

    steps = [dict(step) for step in STEPS]
    steps[3] |= {"tool_calls": [call(2, "rg é")], "observation": observed((2, "none"))}
    read = conversation(atif(steps))

    def called(command):
        written = json.dumps({"name": "bash", "arguments": {"command": command}})
        return f"\n<tool_call>\n{written}\n</tool_call>"

    policy = ScriptedPolicy(["Look. " + called("ls"), called("rg é"), "Done."])
    gateway = make_gateway(policy, renderer=renderer(), tokenizer=toy_tokenizer())
    online, turns = [], []
    for index in (2, 4, 6):  # each assistant message, sampled after the messages recorded before it
        request = ChatRequest.from_params(read.messages[:index], {"tools": [TOOL]})
        await gateway.sample(gateway.prepare(request))
        prompt, tokens = policy.calls[-1].prompt.to_ints(), policy.calls[-1].tokens
        assert prompt[: len(online)] == online
        online = prompt + tokens
        turns.append(Turn(row=0, start=len(prompt) - 1, end=len(online) - 1))

    tokens, rendered = render(renderer(), read)
    assert tokens.tolist() == online and rendered == turns


def test_only_the_valued_turns_are_turns():
    steps = [dict(step) for step in STEPS]
    steps[2]["is_copied_context"] = True
    (copied, copied_turns), (whole, turns) = rendered_by(renderer(), steps), rendered_by(renderer())
    assert copied.tolist() == whole.tolist() and copied_turns == turns[1:]


def test_the_renderer_decides_whether_the_critic_reads_the_reasoning():
    steps = [{**step, "reasoning_content": "Hmm."} if step["source"] == "agent" else step for step in STEPS]
    for strip, kept in ((False, [True, True, True]), (True, [False, False, True])):
        tokens, turns = rendered_by(Qwen3Renderer(toy_tokenizer(), strip_thinking_from_history=strip), steps)
        texts = [toy_tokenizer().decode(tokens[turn.start + 1 : turn.end + 1].tolist()) for turn in turns]
        assert [text.startswith("<think>Hmm.</think>") for text in texts] == kept


ROLLOUT = Rollout(path=None, task="task", reward=1.0)


def test_the_reward_is_every_turn_s_target_and_the_critic_s_tokens_are_the_turns():
    tokens, turns = rendered_by(renderer())
    inputs = tokens[:-1].tolist()
    for granularity in ("turn", "token"):
        each = build_critic_trajectory(
            ROLLOUT, tokens, turns, settings({"value_granularity": granularity, "whitening": "none"})
        )
        target = each.row.datum.loss_fn_inputs["target_tokens"].to_numpy()
        assert each.row.datum.model_input.to_ints() == inputs and target.tolist() == tokens[1:].tolist()
        spans = [(turn.start, turn.end if granularity == "token" else turn.start + 1) for turn in turns]
        valued = [index for start, end in spans for index in range(start, end)]
        assert np.flatnonzero(each.row.critic_mask).tolist() == valued
        assert np.array_equal(each.row.returns, each.row.critic_mask.astype(np.float32))
        # A turn's first value is that of its prompt: the input up to it ends with the assistant's header.
        assert toy_tokenizer().decode(inputs[: spans[0][0] + 1]).endswith("<|im_start|>assistant\n")


def test_the_actor_s_lambda_does_not_reach_the_value_targets():
    tokens, turns = rendered_by(renderer())
    adaptive = {"lambda_schedule": "length_adaptive", "lambda_alpha": 1.0}
    for actor in ({"actor_lambda": 0.1}, adaptive):
        each = build_critic_trajectory(ROLLOUT, tokens, turns, settings({"gamma": 0.5, **actor}))
        assert each.row.returns[each.row.critic_mask].tolist() == [0.25, 0.5, 1.0]


def test_an_overlong_trajectory_keeps_its_first_turns_with_the_whole_trajectory_s_targets():
    tokens, turns = rendered_by(renderer())
    whole = build_critic_trajectory(ROLLOUT, tokens, turns, settings({"gamma": 0.5}))
    assert whole.row.returns[whole.row.critic_mask].tolist() == [0.25, 0.5, 1.0] and not whole.truncated
    end = turns[1].end + 1
    for max_tokens, kept in ((len(tokens), 3), (len(tokens) - 1, 2), (end, 2), (end - 1, 1)):
        each = build_critic_trajectory(ROLLOUT, tokens, turns, settings({"gamma": 0.5}, max_tokens=max_tokens))
        size = turns[kept - 1].end
        assert len(each.turns) == kept and each.truncated == (kept < 3)
        assert each.row.datum.model_input.length == len(each.row.critic_mask) == size < max_tokens
        assert np.array_equal(each.row.returns, whole.row.returns[:size])
    assert (
        build_critic_trajectory(ROLLOUT, tokens, turns, settings(max_tokens=end, overlong_trajectories="drop")) is None
    )
    assert build_critic_trajectory(ROLLOUT, tokens, turns, settings(max_tokens=turns[0].end)) is None


def test_under_lambda_below_1_the_targets_come_from_the_critic_s_values():
    config = settings({"critic_lambda": 0.5}, overlong_trajectories="drop")
    each = build_critic_trajectory(ROLLOUT, *rendered_by(renderer()), config)
    assert not each.row.critic_mask.any()  # it trains nothing before its values are set
    for value, targets in ((0.2, [0.4, 0.6, 1.0]), (0.0, [0.25, 0.5, 1.0])):  # the later values replace the earlier
        each.set_values(np.full(len(each.row.returns), value, dtype=np.float32), config)
        row = each.row
        assert row.returns[row.critic_mask].tolist() == pytest.approx(targets)
        assert row.old_values[row.critic_mask].tolist() == pytest.approx([value] * 3) and row.old_values[0] == 0


@pytest.mark.parametrize("granularity", ["turn", "token"])
@pytest.mark.parametrize("critic_lambda", [1.0, 0.5])
def test_the_value_targets_are_those_of_an_online_batch(granularity, critic_lambda):
    options = {"value_granularity": granularity, "whitening": "none", "critic_lambda": critic_lambda, "gamma": 0.9}
    config = settings(options, overlong_trajectories="drop").ppo
    turns = [Turn(0, 2, 5, reward=0.3), Turn(0, 7, 8), Turn(0, 9, 13, reward=1.0)]
    values = np.random.default_rng(0).random(15, dtype=np.float32)
    online = compute_batch([turns], [values], config)
    returns, mask = value_targets(turns, values, config)
    assert np.array_equal(returns, online.returns[0]) and np.array_equal(mask, online.critic_mask[0])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"ppo": {"critic_lambda": 0.9}}, "overlong_trajectories"),
        ({"ppo": {"critic_lambda": None}}, "critic_lambda"),
        ({"overlong_trajectories": "split"}, "overlong_trajectories"),
        ({"ppo": {"critic": {"url": CRITIC_URL}}}, "base_model"),
        ({"batch_size": 0}, "batch_size"),
        ({"ppo": {"gamma": 2.0}}, "gamma"),
    ],
)
def test_options_that_do_not_fit_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        settings(**changes)
