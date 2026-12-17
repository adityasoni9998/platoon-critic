# Qwen renderers

From the repository root, set `PYTHONPATH=examples` so each process can import `custom_renderers`.
For online training or evaluation, put `package: custom_renderers` on the environment entry and
set `train.renderer_name` or `inference.renderer_name`. For offline training, set both under
`critic_pretrain`.

| Renderer | Use |
|---|---|
| `qwen3_instruct_exact` | Qwen3 Instruct, including Qwen3-4B-Instruct-2507 |
| `qwen3_5_disable_thinking_exact` | Qwen3.5 with thinking disabled |

These renderers preserve the formatting of tool calls and group parallel tool results so the next
prompt can reuse the previous token prefix. Use the same renderer when pretraining a critic for PPO.
For histories that mix assistant turns with and without explicit reasoning, see the
[Open-SWE-Traces renderer](../offline_critic/open_swe_traces/renderer.py).
