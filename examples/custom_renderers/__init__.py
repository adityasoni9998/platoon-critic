"""Renderers for the examples, each registered as its module is imported.

Name the package as the environment entry's ``package`` (offline, ``critic_pretrain.package``), with ``examples`` on
``PYTHONPATH``: every process of a run imports it.

| ``renderer_name`` | Model |
|---|---|
| ``qwen3_instruct_exact`` | Qwen3 instruct, such as Qwen3-4B-Instruct-2507 (:mod:`.qwen3_instruct`) |
| ``qwen3_5_disable_thinking_exact`` | Qwen3.5 without reasoning, such as Qwen3.5-4B (:mod:`.qwen3_5`) |
"""

from custom_renderers import qwen3_5, qwen3_instruct

__all__ = ["qwen3_5", "qwen3_instruct"]
