"""``renderer_name: qwen3_instruct_exact``: tinker-cookbook's Qwen3 instruct renderer, rendering each assistant turn
back as the model sampled it.

Each prompt then extends the prompt and completion before it, so an episode's turns train as one row rather than one
row each, every one of which repeats the conversation so far.  Against ``qwen3_instruct``, it:

* adds no newline between an assistant turn's text and its tool calls;
* writes a tool call's JSON without escaping non-ASCII characters;
* puts the results of parallel tool calls in one user turn, as the Hugging Face chat template does;
* leaves the newline between parallel tool calls out of the turn's text, since rendering the calls writes it;
* keeps a response with a malformed tool call as its raw text.
"""

from __future__ import annotations

import json

import tinker
from tinker_cookbook.renderers import register_renderer
from tinker_cookbook.renderers.base import (
    ContentPart,
    RenderContext,
    RenderedMessage,
    TextPart,
    ToolCall,
    parse_content_blocks,
    parse_response_for_stop_token,
    remove_thinking,
)
from tinker_cookbook.renderers.qwen3 import Qwen3InstructRenderer

from custom_renderers.tool_results import JoinedToolResults

_THINK_START = "<think>"
_THINK_END = "</think>"


def _split_qwen_reasoning_content(content: str) -> tuple[list[ContentPart], str]:
    if _THINK_END not in content:
        return [], content
    thinking_prefix, remaining = content.split(_THINK_END, 1)
    thinking = thinking_prefix.rstrip("\n").split(_THINK_START)[-1].lstrip("\n")
    remaining = remaining.lstrip("\n")
    return ([{"type": "thinking", "thinking": thinking}] if thinking else []), remaining


class Qwen3InstructExactRenderer(JoinedToolResults, Qwen3InstructRenderer):
    """Qwen3 instruct renderer that preserves HF tool-call whitespace exactly."""

    def _format_tool_call(self, tool_call: ToolCall) -> str:
        payload = {
            "name": tool_call.function.name,
            "arguments": json.loads(tool_call.function.arguments),
        }
        return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"

    # As upstream's, without the newline it adds between an assistant turn's text and its tool calls.
    def render_message(self, message, ctx: RenderContext) -> RenderedMessage:
        maybe_newline = "\n" if ctx.idx > 0 else ""

        role = self._get_qwen_role_for_message(message)
        header_str = f"{maybe_newline}<|im_start|>{role}\n"

        content = message["content"]

        if isinstance(content, list):
            parts = content
            if self.strip_thinking_from_history and message["role"] == "assistant" and not ctx.is_last:
                parts = remove_thinking(parts)
            rendered_parts = []
            for part in parts:
                if part["type"] == "thinking":
                    rendered_parts.append(f"<think>{part['thinking']}</think>")
                elif part["type"] == "text":
                    rendered_parts.append(part["text"])
            output_content = "".join(rendered_parts)
        else:
            output_content = content

        if message["role"] == "tool":
            output_content = self._wrap_qwen_tool_response(output_content)

        if message.get("tool_calls"):
            output_content += "\n".join([self._format_tool_call(tool_call) for tool_call in message["tool_calls"]])

        output_content += "<|im_end|>"
        header = tinker.types.EncodedTextChunk(tokens=self.tokenizer.encode(header_str, add_special_tokens=False))
        output = [tinker.types.EncodedTextChunk(tokens=self.tokenizer.encode(output_content, add_special_tokens=False))]
        return RenderedMessage(header=header, output=output)

    def _drop_newlines_between_calls(self, message, response: list[int]) -> None:
        # Upstream's parse puts the text between two calls in the turn's content, before both.
        sampled, _ = parse_response_for_stop_token(
            self._normalize_response_tokens(response), self.tokenizer, self._end_message_token
        )
        parsed = parse_content_blocks(
            sampled["content"].replace("</tool_call>\n<tool_call>", "</tool_call><tool_call>")
        )
        if parsed is not None:
            message["content"] = parsed[0]

    def parse_response(self, response: list[int]):
        parsed_message, parse_success = super().parse_response(response)
        # Upstream's parse, unless a tool call is malformed: then the response's text as sampled.
        if not parse_success or not parsed_message.get("unparsed_tool_calls"):
            if len(parsed_message.get("tool_calls") or []) > 1:
                self._drop_newlines_between_calls(parsed_message, response)
            return parsed_message, parse_success

        response = self._normalize_response_tokens(response)
        assistant_message, parse_success = parse_response_for_stop_token(
            response, self.tokenizer, self._end_message_token
        )
        if not parse_success:
            return assistant_message, False

        assert isinstance(assistant_message["content"], str)
        thinking_parts, content = _split_qwen_reasoning_content(assistant_message["content"])
        if thinking_parts:
            assistant_message["content"] = thinking_parts
            if content:
                assistant_message["content"].append(TextPart(type="text", text=content))
        else:
            assistant_message["content"] = content
        return assistant_message, True


register_renderer(
    "qwen3_instruct_exact",
    lambda tokenizer, image_processor=None: Qwen3InstructExactRenderer(tokenizer),
)
