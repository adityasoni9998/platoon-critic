"""A trajectory in Harbor's interchange format, ATIF, as the chat messages it records (:func:`read_conversation`), in
the OpenAI shape agents send platoon's model gateway.

A system or a user step is a message.  An agent step is an assistant message, its text and its tool calls, and then
its observation: a tool message per result of a tool call, or, for an agent that calls no tools, a user message.  The
critic values each agent step that is a model call of this trajectory: not one copied from an earlier trajectory for
context (``is_copied_context``), nor one no model made (``llm_call_count`` 0); both stay in the conversation.  An
agent step's reasoning is a thinking part of its message's content, as tinker-cookbook's renderers read it, and the
renderer decides whether the critic reads it.  Token ids are left out: they are those of the model that acted, not the
critic's.

What has no faithful reading raises :class:`Unreadable` with the reason: images and audio, subagents, a trajectory
continued in another file, and a malformed one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class Unreadable(Exception):
    """A trajectory the critic cannot train on; the message is the reason it is counted under."""


@dataclass
class Conversation:
    """A trajectory's messages, which of them the critic values (model calls), and the tools the agent was shown."""

    messages: list[dict[str, Any]]
    valued: list[bool]
    tools: list[dict[str, Any]] | None = None


def read_conversation(path: Path) -> Conversation:
    """The conversation of the ATIF document at ``path`` (the module's docstring)."""

    try:
        trajectory = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise Unreadable("an unreadable trajectory.json") from error
    if not isinstance(trajectory, dict) or not isinstance(trajectory.get("steps"), list):
        raise Unreadable("a trajectory.json that is not ATIF")
    try:
        return conversation(trajectory)
    except (AttributeError, KeyError, TypeError) as error:
        raise Unreadable("a malformed trajectory.json") from error


def conversation(trajectory: dict[str, Any]) -> Conversation:
    """The conversation of an ATIF document."""

    if trajectory.get("continued_trajectory_ref"):
        raise Unreadable("a continued trajectory")
    if trajectory.get("subagent_trajectories"):
        raise Unreadable("subagents")
    messages: list[dict[str, Any]] = []
    valued: list[bool] = []

    def add(message: dict[str, Any], value: bool = False) -> None:
        messages.append(message)
        valued.append(value)

    for step in trajectory["steps"]:
        source, calls = step["source"], step.get("tool_calls") or []
        message: dict[str, Any] = {
            "role": "assistant" if source == "agent" else source,
            "content": _text(step.get("message")),
        }
        if source == "agent" and step.get("reasoning_content"):
            thinking = {"type": "thinking", "thinking": step["reasoning_content"]}
            message["content"] = [thinking, {"type": "text", "text": message["content"]}]
        if not all(call["function_name"] for call in calls):
            raise Unreadable("a tool call without a name")
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["tool_call_id"],
                    "type": "function",
                    "function": {
                        "name": call["function_name"],
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                }
                for call in calls
            ]
        add(message, source == "agent" and not step.get("is_copied_context") and step.get("llm_call_count") != 0)
        for result in (step.get("observation") or {}).get("results") or []:
            if result.get("subagent_trajectory_ref"):
                raise Unreadable("subagents")
            content = _text(result.get("content"))
            if calls:
                add({"role": "tool", "tool_call_id": result.get("source_call_id"), "content": content})
            else:
                add({"role": "user", "content": content})
    if not any(valued):
        raise Unreadable("no model call")
    tools = (trajectory.get("agent") or {}).get("tool_definitions")
    return Conversation(messages, valued, tools or None)


def _text(content: Any) -> str:
    """A message's text, whether a string or a list of text parts."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if any(part.get("type") != "text" for part in content):
        raise Unreadable("images or audio")
    return "".join(part.get("text") or "" for part in content)
