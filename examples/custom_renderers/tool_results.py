"""The results of parallel tool calls in one user turn, as Qwen's chat templates put them."""

from __future__ import annotations

from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.renderers.base import Message


class JoinedToolResults:
    """Put before a tinker-cookbook Qwen renderer, which opens a user turn for each result: joins them for the prompt a
    model samples from and for the row a critic trains on offline, so that both have the same tokens."""

    def build_generation_prompt(self, messages, role="assistant", prefill=None):
        return super().build_generation_prompt(join_tool_results(messages), role=role, prefill=prefill)

    def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
        return super().build_supervised_example(join_tool_results(messages), train_on_what=train_on_what)


def join_tool_results(messages: list[Message]) -> list[Message]:
    """``messages`` with each run of tool messages as one, whose text closes and opens the tags between two results."""

    joined: list[Message] = []
    for message in messages:
        if message["role"] == "tool" and joined and joined[-1]["role"] == "tool":
            content = f"{_text(joined[-1])}\n</tool_response>\n<tool_response>\n{_text(message)}"
            joined[-1] = {**joined[-1], "content": content}
        else:
            joined.append(message)
    return joined


def _text(message: Message) -> str:
    content = message["content"]
    return content if isinstance(content, str) else "".join(part["text"] for part in content if part["type"] == "text")
