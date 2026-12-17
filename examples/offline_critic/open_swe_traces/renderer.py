"""Render mixed teacher histories with one thinking block per assistant turn."""

from custom_renderers.qwen3_5 import Qwen35DisableThinkingExactRenderer
from tinker_cookbook.renderers import register_renderer


class OpenSWETracesRenderer(Qwen35DisableThinkingExactRenderer):
    """Preserve recorded reasoning. Only insert an empty thinking block on turns without reasoning."""

    def _assistant_header_suffix(self, message, ctx):
        content = message["content"]
        if isinstance(content, list) and any(part["type"] == "thinking" for part in content):
            return ""
        return super()._assistant_header_suffix(message, ctx)


register_renderer(
    "open_swe_traces_qwen3_5",
    lambda tokenizer, image_processor=None: OpenSWETracesRenderer(
        tokenizer, image_processor=image_processor, strip_thinking_from_history=False
    ),
)
