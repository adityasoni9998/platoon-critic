"""The codescout harness: one OpenHands SDK agent for CodeScout code localization, run headless against platoon's
model gateway inside the task sandbox.

The ``codescout`` spec copies this file into the agent's state directory and runs it with the ``openhands-1.54.0``
toolchain's interpreter (``{toolchain}/bin/python3 -I``), so it needs that toolchain's pinned SDK and nothing else.

It follows platoon's built-in ``run_openhands.py`` runner (reasoning replay, one attempt per model call, no
condenser, skills or delegation, ``--max-iterations`` as the step limit), with CodeScout's agent:

* tools: the SDK's terminal and ``localization_finish`` (structured file/class/function locations), with no default
  tools (``include_default_tools=[]``), so the SDK's ``finish`` and ``think`` are not offered;
* system prompt: CodeScout's ``system_prompt.j2`` (an asset copied next to this file);
* ``localization_finish`` ends the conversation (status FINISHED).

When the agent stops, the runner writes ``--result-file`` (JSON): the conversation status, the number of model turns
(distinct LLM response ids of the agent's actions and messages, so parallel tool calls count once), and the
submitted locations when exactly one ``localization_finish`` call was made, else null.  The task's tests read that
file and compute the reward (``score.py``).  The runner deletes the file before the agent starts and writes it
after the agent has stopped, so nothing the agent wrote there survives.

Exit codes: 0 the agent finished, 3 it reached ``--max-iterations``, 4 the SDK found it stuck, 1 anything else.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import traceback
from collections.abc import Sequence
from typing import TYPE_CHECKING

from openhands.sdk import LLM, Action, Agent, AgentContext, Conversation, Observation, TextContent, Tool
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent, MessageEvent
from openhands.sdk.tool import ToolAnnotations, ToolDefinition, ToolExecutor, register_tool
from openhands.tools.terminal import TerminalTool
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from openhands.sdk.conversation.base import BaseConversation

EXIT_FINISHED, EXIT_ERROR, EXIT_ITERATION_LIMIT, EXIT_STUCK = 0, 1, 3, 4
SYSTEM_PROMPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.j2")
# The one line of system_prompt.j2 that states the turn budget; --prompt-turns rewrites its number, which for 6 gives
# the CodeScout-4B prompt (benchmarks' system_prompt_custom_finish_6turns.j2) byte for byte.
PROMPT_TURNS_LINE = "- You have up to {turns} turns to explore and return your answer"
PROMPT_TURNS_DEFAULT = 4  # what system_prompt.j2 says


# --- localization_finish ------------------------------------------------------------------------------------------


class CodeLocation(BaseModel):
    """A single code location with optional class and function."""

    file: str = Field(description="Path to the file (required)")
    class_name: str | None = Field(default=None, description="Class name (optional)")
    function_name: str | None = Field(default=None, description="Function/method name (optional)")


class LocalizationFinishAction(Action):
    """Action for submitting final localization results."""

    locations: list[CodeLocation] = Field(
        description="""List of code locations to modify. Each location in this list must have:
- file: Path to the file relative to the repository root (required)
- class_name: Class name (optional, omit for changes to imports, global variables, and global functions)
- function_name: Function/method name (optional, omit for changes that edit parts of a file outside of any particular function)
"""  # noqa: E501
    )


class LocalizationFinishObservation(Observation):
    """Observation returned after submitting localization results."""


def locations_to_dict_list(locations: list[CodeLocation]) -> list[dict]:
    return [{"file": loc.file, "class_name": loc.class_name, "function_name": loc.function_name} for loc in locations]


class LocalizationFinishExecutor(ToolExecutor):
    def __call__(
        self, action: LocalizationFinishAction, conversation: BaseConversation | None = None
    ) -> LocalizationFinishObservation:
        try:
            text = json.dumps(locations_to_dict_list(action.locations), indent=2)
            conversation.state.execution_status = ConversationExecutionStatus.FINISHED
            return LocalizationFinishObservation.from_text(text=text)
        except Exception:
            return LocalizationFinishObservation.from_text(text="")


TOOL_DESCRIPTION = """Submit your final code localization results.

Use this tool when you have identified all relevant files, classes, and functions that need to be modified to address the issue described in the problem statement.

Provide a structured list of locations. Each location must have:
- file: Path to the file relative to the root of the repository (required)
- class_name: Class name (optional)
- function_name: Function/method name (optional)

You must submit a list of locations that require modification and for each location you must follow the below rules in your output:
1. If the required modifications belong to a specific function that belongs to a class, provide the file path, class name, and function name.
2. If the required modification belongs to a function that is not part of any class, provide the file path and function name.
3. If the required modification does not belong to any specific class or a function (e.g. global variables, imports, new class, new global function etc.), it is sufficient to provide only the file path.
4. If the required modification belongs to a class (e.g. adding a new method to a class, changing the class inheritance), provide the file path and class name. If you are modifying the __init__ method of a class, you should provide the function name as well.

IMPORTANT:
1. If multiple different edits need to be edited in the same file, you should create separate entries for each edit, specifying the same file path but different class/function names as applicable. Each entry should compulsorily include the file path.
2. Do NOT include duplicate entries in your output for which the file, class, and function names are all identical.
3. Ensure that the file paths are accurate and relative to the root of the repository without any leading "./" or "/". All locations must be valid and exist in the codebase and this applies to class and function names as well.
4. Aim for high precision (all returned locations are relevant) and high recall (no relevant locations missed).
5. The agent will terminate its execution after you call this tool.
"""  # noqa: E501


class LocalizationFinishTool(ToolDefinition[LocalizationFinishAction, LocalizationFinishObservation]):
    """Tool for submitting final code localization results."""

    @classmethod
    def create(cls, conv_state, **params) -> Sequence[LocalizationFinishTool]:  # noqa: ARG003
        if params:
            raise ValueError("LocalizationFinishTool doesn't accept parameters")
        return [
            cls(
                action_type=LocalizationFinishAction,
                observation_type=LocalizationFinishObservation,
                description=TOOL_DESCRIPTION,
                executor=LocalizationFinishExecutor(),
                annotations=ToolAnnotations(
                    title="localization_finish",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
            )
        ]


register_tool("LocalizationFinishTool", LocalizationFinishTool)


# --- the agent's LLM (as platoon's run_openhands.py: reasoning replay keeps each prompt a prefix extension) -------


class ReplayLLM(LLM):
    """An LLM that sends each assistant turn back as it was sampled."""

    def _model_features(self):  # type: ignore[override]
        return dataclasses.replace(super()._model_features(), send_reasoning_content=True)

    def _to_chat_dicts(self, messages):  # type: ignore[override]
        wire = super()._to_chat_dicts(messages)
        for message, serialized in zip(messages, wire, strict=True):
            if message.role != "assistant":
                continue
            texts = [item.text for item in message.content if isinstance(item, TextContent)]
            if texts:  # the SDK drops whitespace-only text from tool-call turns; it is part of the sampled prefix
                serialized["content"] = "\n".join(texts)
        return wire


def system_prompt_file(turns: int, out_dir: str) -> str:
    """system_prompt.j2, or a copy in ``out_dir`` whose turn-budget line names ``turns`` instead of four."""

    if turns == PROMPT_TURNS_DEFAULT:
        return SYSTEM_PROMPT_FILE
    with open(SYSTEM_PROMPT_FILE, encoding="utf-8") as handle:
        text = handle.read()
    line = PROMPT_TURNS_LINE.format(turns=PROMPT_TURNS_DEFAULT)
    if text.count(line) != 1:
        raise RuntimeError(f"system_prompt.j2 must state its turn budget exactly once as {line!r}")
    path = os.path.join(out_dir, f"system_prompt_{turns}turns.j2")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(line, PROMPT_TURNS_LINE.format(turns=turns)))
    return path


def build_agent(llm_timeout_s: int, *, num_retries: int = 0, system_prompt_filename: str = SYSTEM_PROMPT_FILE) -> Agent:
    llm = ReplayLLM(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        # Out of the environment the agent's terminal inherits.
        api_key=os.environ.pop("LLM_API_KEY"),
        usage_id="agent",
        timeout=llm_timeout_s,
        num_retries=num_retries,
        force_string_serializer=True,
    )
    return Agent(
        llm=llm,
        tools=[Tool(name=TerminalTool.name), Tool(name="LocalizationFinishTool")],
        system_prompt_filename=system_prompt_filename,
        include_default_tools=[],
        agent_context=AgentContext(skills=[], load_user_skills=False, load_public_skills=False),
    )


# --- what the grade reads ---------------------------------------------------------------------------------------


def structured_locations(events) -> list[dict] | None:
    """The single structured localization submission, or None (no call, or more than one)."""

    finishes = [
        event
        for event in events
        if isinstance(event, ActionEvent)
        and event.source == "agent"
        and isinstance(event.action, LocalizationFinishAction)
    ]
    if len(finishes) != 1:
        return None
    return locations_to_dict_list(finishes[0].action.locations)


def count_llm_calls(events) -> int:
    """Distinct model turns, grouping parallel tool calls together."""

    return len(
        {
            event.llm_response_id
            for event in events
            if isinstance(event, (ActionEvent, MessageEvent))
            and event.source == "agent"
            and getattr(event, "llm_response_id", None) is not None
        }
    )


def exit_code(status: str, events) -> int:
    if status == "finished":
        return EXIT_FINISHED
    if status == "stuck":
        return EXIT_STUCK
    for event in reversed(events):
        if type(event).__name__ == "ConversationErrorEvent" and getattr(event, "code", None) == "MaxIterationsReached":
            return EXIT_ITERATION_LIMIT
    return EXIT_ERROR


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--instruction-file", required=True)
    parser.add_argument("--max-iterations", type=int, required=True, help="model calls the agent may make")
    parser.add_argument("--final-message-file", required=True)
    parser.add_argument("--result-file", required=True, help="where the grade reads the submission and turn count")
    parser.add_argument("--llm-timeout", type=int, default=3600, help="seconds one model call may take")
    parser.add_argument("--num-retries", type=int, default=0)
    parser.add_argument(
        "--prompt-turns",
        type=int,
        default=PROMPT_TURNS_DEFAULT,
        help="the turn budget the system prompt states (the hard limit is --max-iterations)",
    )
    args = parser.parse_args(argv)
    if args.max_iterations < 1:
        parser.error("--max-iterations must be at least 1")
    if args.prompt_turns < 1:
        parser.error("--prompt-turns must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"codescout: settings {json.dumps(vars(args))}", flush=True)
    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
    if os.path.lexists(args.result_file):
        os.remove(args.result_file)
    with open(args.instruction_file, encoding="utf-8") as handle:
        instruction = handle.read()

    started = time.monotonic()
    conversation = Conversation(
        agent=build_agent(
            args.llm_timeout,
            num_retries=args.num_retries,
            system_prompt_filename=system_prompt_file(args.prompt_turns, os.path.dirname(args.result_file)),
        ),
        workspace=os.getcwd(),
        max_iteration_per_run=args.max_iterations,
    )
    error = None
    try:
        conversation.send_message(instruction)
        conversation.run()
    except Exception as exc:  # the SDK raises ConversationRunError for a failed model call or tool
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    events = list(conversation.state.events)
    status = str(getattr(conversation.state.execution_status, "value", conversation.state.execution_status))
    code = EXIT_ERROR if error else exit_code(status, events)
    locations = structured_locations(events)
    result = {
        "status": status,
        "exit_code": code,
        "error": error,
        "num_turns": count_llm_calls(events),
        "locations": locations,
        "seconds": round(time.monotonic() - started, 1),
    }
    if os.path.lexists(args.result_file):  # the agent's terminal may have made one; never trust it
        os.remove(args.result_file)
    with open(args.result_file, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
    with open(args.final_message_file, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(locations) if locations is not None else "")
    print("codescout: " + json.dumps({k: v for k, v in result.items() if k != "locations"}), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
