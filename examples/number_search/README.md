# Number Search

The agent guesses a hidden number using feedback from the environment. Platoon supplies the tasks.
Run `uv sync` from the repository root and set `TINKER_API_KEY`. Use the Qwen3-4B-Instruct-2507 actor
on port 10613. For learned values, also start a [critic server](../../README.md#the-critics-server)
on port 10614.

```bash
uv run platoon train examples/number_search/ppo_number_search_smoke.yaml
```

| Training config | Tasks × attempts per step | Credit |
|---|---|---|
| `ppo_number_search_smoke.yaml` | 8 × 1 | Turn critic, four steps including one warmup |
| `cispo_number_search_32x8.yaml` | 32 × 8 | Group baseline, actor only |
| `cispo_critic_number_search_256x1.yaml` | 256 × 1 | Token critic, length-adaptive actor lambda |
| `cispo_turn_critic_number_search_256x1.yaml` | 256 × 1 | Turn critic, constant actor lambda |

The three longer runs use the CodeAct harness and train for 150 steps. The smoke test uses ReAct.
Replace the filename in the command to choose a run. Logs default to `/tmp/runs`.

## Evaluate

These configs use CodeAct on the validation split, with four attempts per task. Set
`inference.model_path` to evaluate a saved sampler checkpoint. Omitting it uses the server's weights.

```bash
export TINKER_BASE_URL=http://127.0.0.1:10613
uv run platoon eval examples/number_search/eval_number_search_val.yaml
```

Use `eval_number_search_val_temp1.yaml` for the training sampling settings.
