"""``renderer_name: qwen3_5_disable_thinking_exact``: tinker-cookbook's Qwen3.5 renderer without reasoning, rendering
each assistant turn back as the model sampled it.

Each prompt then extends the prompt and completion before it, so an episode's turns train as one row rather than one
row each.  Against ``qwen3_5_disable_thinking``, it:

* keeps the empty ``<think>`` block, which every generation starts after, in all assistant turns, not only those after
  the last user message;
* adds no blank line between an assistant turn's text and its tool calls: the sampled text ends with its own;
* keeps the indentation of a tool call's values, and the type the tool's schema gives them: a string ``"123"`` stays
  one;
* writes a value that is not a string as JSON (``true``, not ``True``), without escaping non-ASCII characters;
* declares the tools as the Hugging Face chat template does;
* puts the results of parallel tool calls in one user turn, as that template does;
* leaves the newline between parallel tool calls out of the turn's text, since rendering the calls writes it;
* keeps a response with a malformed tool call as its raw text.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tinker_cookbook.renderers import register_renderer
from tinker_cookbook.renderers.base import (
    Message,
    RenderContext,
    TextPart,
    ToolCall,
    ToolSpec,
    parse_response_for_stop_token,
)
from tinker_cookbook.renderers.qwen3_5 import Qwen3_5DisableThinkingRenderer

from custom_renderers.tool_results import JoinedToolResults

_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION = re.compile(r"\s*<function=(?P<name>[^>\n]+)>(?P<body>.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=(?P<name>[^>\n]+)>(?P<value>.*?)</parameter>", re.DOTALL)


class Qwen35DisableThinkingExactRenderer(JoinedToolResults, Qwen3_5DisableThinkingRenderer):
    """Qwen3.5 renderer without reasoning that renders a sampled turn back exactly."""

    def create_conversation_prefix_with_tools(self, tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
        prefix = super().create_conversation_prefix_with_tools(tools, system_prompt.strip())
        if tools:
            upstream = "\n".join(json.dumps(tool) for tool in tools)
            wrapped = [json.dumps({"type": "function", "function": tool}, ensure_ascii=False) for tool in tools]
            assert prefix[0]["content"].count(upstream) == 1
            prefix[0]["content"] = prefix[0]["content"].replace(upstream, "\n".join(wrapped))
        return prefix

    def _assistant_header_suffix(self, message: Message, ctx: RenderContext) -> str:
        return "<think>\n\n</think>\n\n"

    def _format_tool_calls_chunks(self, message: Message) -> list[TextPart]:
        return [
            TextPart(type="text", text="\n".join(self._format_tool_call_xml(call) for call in message["tool_calls"]))
        ]

    def _format_tool_call_xml(self, tool_call: ToolCall) -> str:
        lines = [f"<tool_call>\n<function={tool_call.function.name}>"]
        for name, value in json.loads(tool_call.function.arguments or "{}").items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(f"<parameter={name}>\n{text}\n</parameter>")
        return "\n".join([*lines, "</function>\n</tool_call>"])

    # platoon's gateway passes the request's tools to a renderer that takes them.
    def parse_response(self, response: list[int], tools: list[dict[str, Any]] | None = None) -> tuple[Message, bool]:
        message, parsed = parse_response_for_stop_token(response, self.tokenizer, self._end_message_token)
        if not parsed:
            return message, False
        # The text before the first call, then each call's inside and the text after it.
        first, *rest = _TOOL_CALL.split(message["content"])
        functions = [tool["function"] for tool in tools or []]
        schemas = {each["name"]: (each.get("parameters") or {}).get("properties") or {} for each in functions}
        calls = [_parse_call(call, schemas) for call in rest[::2]]
        if calls and None not in calls:
            message["content"] = first + "".join(text for text in rest[1::2] if text.strip())
            message["tool_calls"] = calls
        return message, True


def _parse_call(text: str, schemas: dict[str, dict[str, Any]]) -> ToolCall | None:
    """The tool call a ``<tool_call>`` block holds, given each tool's parameters' schemas; None when malformed."""

    function = _FUNCTION.fullmatch(text)
    if function is None or _PARAMETER.sub("", function["body"]).strip():
        return None
    name = function["name"].strip()
    arguments = {}
    for parameter in _PARAMETER.finditer(function["body"]):
        key = parameter["name"].strip()
        # The template's newline on each side is not the value's.
        value: Any = parameter["value"].removeprefix("\n").removesuffix("\n")
        if schemas.get(name, {}).get(key, {}).get("type") != "string":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        arguments[key] = value
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))


register_renderer(
    "qwen3_5_disable_thinking_exact",
    lambda tokenizer, image_processor=None: Qwen35DisableThinkingExactRenderer(
        tokenizer, image_processor=image_processor, strip_thinking_from_history=False
    ),
)
