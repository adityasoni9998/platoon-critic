# Offline critic training on Recursive Task Synthesis

This example prepares the [Zhongzhi1228 RST trajectories](https://huggingface.co/datasets/Zhongzhi1228/Recursive-Task-Synthesis-Trajectories)
for the [offline critic](../../../README.md#offline-critic-training). Run from the repository root after `uv sync`.

## Prepare the dataset

```bash
EX=examples/offline_critic/terminal_agent_rst
uv run python "$EX/prepare.py"
```

The converter writes `rst-train/`, `rst-val/` and `manifest.json` under `/tmp/platoon-critic/rst`.
Use `--out` to choose a different directory and update both split paths in [train.yaml](train.yaml).
Set `HF_HUB_CACHE` to change where Hugging Face stores the archives.

For a small task-only pilot, use `--max-shards 1 --val-fraction 0.05 --out /path/to/pilot`.
Passing `--val-fraction` disables the actor holdout. The output directory must be new.
Pass `--source /path/to/snapshot` to read local `metadata/trajectories.parquet` and `data/trajectories-*.tar` files.

The original run used 327,189 trials. Requiring an ATIF trajectory, a binary reward and no recorded exception
leaves 231,092. The actor split also drops 61 continuations that require context from another file.
Actor names come from `result.json` because the Parquet index only identifies the provider.
Training excludes all GPT-OSS trials and every validation `task_group_id` across all actors.

| Actor | Training | Validation |
|---|---:|---:|
| Qwen3.5-27B | 33,887 | 125 |
| Qwen3.6-27B-base | 28,536 | 125 |
| qwen35-27b-iter0000161-hf | 119,387 | 125 |
| gpt-oss-120b | 0 | 125 |
| Total | 181,810 | 500 |

With seed 42, the script ranks task groups by actor coverage, breaking ties randomly. It selects one random
rollout per actor per selected group without conditioning on reward. All four actors share eight groups.
GPT-OSS and the first two Qwen actors share 117 additional groups. The checkpoint has 117 more groups.
The trainer aggregates all 500 validation rollouts. Use a multiple of four for `--val-size`.
Before rendering, training has 47,773 successes across 2,003 task groups and validation has 143 successes
across 242 groups.

The script copies `trajectory.json` unchanged to `agent/trajectory.json` and sets `task_name` in
`result.json` to the task group. Terminus-2's inline JSON analysis, plan and commands remain assistant
text, including GPT-OSS's inline Harmony reasoning when present. Terminal observations are masked user
messages. The script never executes recorded commands.

## Train

Start a [Miles critic server](../../../README.md#the-critics-server) for `Qwen/Qwen3.5-4B` on port 10614
with `--max-tokens-per-gpu 65536 --sglang-context-length 65537`. Set `TINKER_API_KEY` for that server.

```bash
export PYTHONPATH="examples${PYTHONPATH:+:$PYTHONPATH}"
uv run platoon-critic train "$EX/train.yaml"
```

With gamma and lambda both 1, each valued assistant token gets the original terminal outcome. Truncation
keeps complete turns within 65,536 tokens. The trainer validates every 25 steps and saves every 50.
For the smaller run, override `dataset.train_paths=[/path/to/pilot/rst-train]` and
`dataset.validation_paths=[/path/to/pilot/rst-val]`.

For a server running Qwen3-4B-Instruct-2507, reuse the same dataset and give the run a separate name.

```bash
uv run platoon-critic train "$EX/train.yaml" \
  ppo.critic.base_model=Qwen/Qwen3-4B-Instruct-2507 \
  critic_pretrain.renderer_name=qwen3_instruct_exact \
  stats.trial_name=rst-qwen3-4b-instruct-2507
```
