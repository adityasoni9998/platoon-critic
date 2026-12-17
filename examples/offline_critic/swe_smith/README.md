# Offline critic on SWE-smith XML trajectories

This example uses the [XML split of SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/tree/main/data).
XML actions stay in the assistant's text. The critic values assistant turns and masks user observations.
The binary outcome comes from `resolved`. Preparation reads neither the patch column nor other splits.

## Prepare once

Follow the [shared setup](../README.md#run-an-example) with a Qwen3.5-4B critic.

```bash
export PYTHONPATH=examples
EX=examples/offline_critic/swe_smith
uv run python "$EX/prepare.py"
uv run platoon-critic train "$EX/train.yaml"
```

By default, `prepare.py` writes the splits and `manifest.json` under `/tmp/platoon-critic/swe-smith-xml`.
Use `--out` to choose a new directory and update [train.yaml](train.yaml). The manifest records the
downloaded revision for reproducibility.

## Split

In the example run, 26,076 XML rows contained 23,821 distinct trajectory IDs. Preparation rejects conflicting copies.
Claude 3.5 Sonnet and GPT-4o share 210 issues with identical system and first user messages.
Seed 42 selects one attempt per actor per issue, independently of outcome and length.
Training excludes every attempt on those issues and every GPT-4o rollout. Repositories may overlap.

| Directory | Actor | Rollouts | Successes |
|---|---|---:|---:|
| `train` | Claude 3.5 and 3.7 Sonnet | 20,773 | 8,509 |
| `val-claude-3.5` | Claude 3.5 Sonnet | 210 | 127 |
| `val-gpt-4o` | GPT-4o | 210 | 86 |

Validation reports loss and explained variance for each actor and for both together.
Each metric uses valued token positions, so longer assistant responses carry more weight.

The run uses a 65,536-token context, token-level targets with gamma and lambda set to one,
and one epoch at batch size 256. Validation runs every 25 steps and checkpoints are saved
every 50 steps. The trainer also validates and saves at the end.

## Privileged critic

The optional provider looks up each issue in the [current SWE-smith tasks](https://huggingface.co/datasets/SWE-bench/SWE-smith/tree/main/data).
The task diff introduces the bug. [SWE-smith's evaluator](https://github.com/SWE-bench/SWE-smith/blob/main/swesmith/harness/utils.py#L71-L83)
reverses that diff for the reference fix. Preparation reverses each patch, checks it round-trips, and compares its
per-file line counts with Git's reverse operation. It never reads the rollout's submitted patch.

For each matched task, the first user prompt includes the reference fix, available file, module and function
locations from [SWE-smith-py-code-search](https://huggingface.co/datasets/adityasoni17/SWE-smith-py-code-search),
test file paths and the binary reward criteria. Locations require an identical issue ID and task patch.
The prompt lists unique paths separately for Fail-to-Pass and Pass-to-Pass tests. A file can appear in both lists.
Preparation takes the path before the first `::` in each test ID. It reports a count for tests without a path
and marks empty groups as `(none)`.

After preparing the rollouts, build the reference map with Git installed. Then run the two-epoch
privileged recipe, which inherits the baseline config and has its own trial name.

```bash
export PYTHONPATH=examples
EX=examples/offline_critic/swe_smith
uv run python "$EX/privileged.py"
uv run platoon-critic train "$EX/train_privileged.yaml"
```

The map defaults to `privileged.json` in the rollout directory. For custom paths, pass
`--rollouts /path/to/splits --out /path/to/privileged.json` to `privileged.py` and export
`SWE_SMITH_PRIVILEGED_INFO=/path/to/privileged.json` before training. Each worker caches the
map in memory. Preparation refuses to overwrite an existing file.

Preparation reports how many issues have patches, tests and location annotations. Coverage varies by release.
Unmatched issues keep their original prompt. A missing JSON file raises an error.
The trainer counts reference text toward the same 65,536-token budget as the rollout.
It drops a rollout if its first assistant turn no longer fits.
