# Nebius SWE-rebench

[OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
contain multiple attempts per issue. The converter uses `resolved` as the outcome, marks infrastructure
failures invalid, and assigns whole repositories to validation by hash (`--val-fraction 0.05`).

Follow the [shared setup](../README.md#run-an-example) and run from the repository root.

```bash
export PYTHONPATH=examples
EX=examples/offline_critic/nebius
uv run python "$EX/prepare.py"
uv run platoon-critic train "$EX/train.yaml"
```

The output under `/tmp/platoon-critic/nebius` contains `nebius-train` and `nebius-val`.
Use `--limit 2000` for a smaller conversion that keeps all attempts for each selected issue.
For a new conversion choose a fresh `--out` and update the paths in [train.yaml](train.yaml).

The default critic uses Qwen3-4B-Instruct-2507, one value per assistant turn and a 65,536-token
window. For Qwen3.5-4B without reasoning, change `ppo.critic.base_model` to `Qwen/Qwen3.5-4B`
and `critic_pretrain.renderer_name` to `qwen3_5_disable_thinking_exact`. Use a distinct trial name.
