# Open-SWE-Traces critic experiment

The dataset uses the SWE-rebench-v2 tasks from [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces).
It combines OpenHands, SWE-agent, mini-SWE-agent, Claude Code and OpenCode from v1.0 through v1.2.
The source is distributed under CC BY 4.0 with additional terms for the underlying repositories.
Use the source card and the repository licenses when redistributing data.

## Prepare and train

Follow the [shared setup](../README.md#run-an-example) with a Qwen3.5-4B critic.

```bash
export PYTHONPATH=examples
EX=examples/offline_critic/open_swe_traces
uv run python "$EX/prepare.py"
uv run platoon-critic train "$EX/train.yaml"
```

The converter uses PyArrow to index metadata and then reads conversations in small batches.
It writes all five splits and `manifest.json` under `/tmp/platoon-critic/open-swe-traces`.
Use `--source` for a local snapshot containing `data/<harness>/<model>/swe-rebench-v2/*.parquet`.
For a different `--out`, update the paths in [train.yaml](train.yaml).

## Training data

Each training actor contributes 5,000 resolved and 5,000 unresolved trajectories, at most one per issue.
The original run covered 18,358 issues in 2,495 repositories. The actors are MiniMax-M2.5, Qwen3.5-122B,
Qwen3.6-27B and Qwen3.8-27B. DeepSeek-V4-Flash-0731 is held out entirely. The split excludes
unknown outcomes (`resolved = -1`). Equal class frequencies shift the training prior away from the
source pass rate. Longer assistant responses also carry more weight in the token objective.

The following counts and rendering measurements describe the original run. Check your manifest after rebuilding.

| Harness | Training trajectories |
|---|---:|
| OpenHands | 14,562 |
| SWE-agent | 12,808 |
| mini-SWE-agent | 9,404 |
| Claude Code | 1,584 |
| OpenCode | 1,642 |

## Validation

The four panels use issues available under all five models. Each has 500 attempts selected without regard
to success or length. Each seen-actor panel has 125 attempts from each training model.

| Directory | Actor | Issue | Repository | Resolved |
|---|---|---|---|---:|
| `val-unseen-actor-seen-task` | Held out | Seen | Seen | 203 |
| `val-unseen-actor-unseen-repo` | Held out | New | New | 233 |
| `val-seen-actor-unseen-task-seen-repo` | Seen | New | Seen | 226 |
| `val-seen-actor-unseen-repo` | Seen | New | New | 234 |

- Cases 1 and 3 use different issues from the same 500 repositories. All four training actors have
  attempted each case 1 issue. Every attempt on a case 3 issue is excluded from training.
- Cases 2 and 4 share the same 500 issues across 100 repositories excluded in full from training.
  Compare these cases for transfer to a new actor on new repositories. DeepSeek is available only with
  OpenHands, so harness and actor effects can both affect the difference.
- Identity is based on `instance_id` and case-normalized repository name. Agent prompts can differ.
  Aggregate validation counts both attempts on each matched issue. Report the individual panels too.

### Rendering audit

The Qwen3.5 renderer below handled all validation rows and a sample of 2,000 training trials
(`random.Random(42).sample(sorted(train.iterdir()), 2000)`). The positive token share is the
fraction of retained, supervised assistant tokens from resolved trajectories.

| Panel | Truncated at 64K | Truncated at 96K | Truncated at 128K | Positive token share at 128K |
|---|---:|---:|---:|---:|
| Training sample | 965/2,000 | 341/2,000 | 137/2,000 | 43.9% |
| 1 | 101/500 | 20/500 | 3/500 | 31.3% |
| 2 | 89/500 | 15/500 | 4/500 | 34.8% |
| 3 | 231/500 | 68/500 | 24/500 | 41.2% |
| 4 | 218/500 | 63/500 | 17/500 | 41.9% |

The retained prefix keeps the original outcome target. Even on the same issues, cases 2 and 4
have different truncation rates, so differences in EV can reflect how much of the attempt is visible.

## Representation and metrics

Each trial contains Harbor `result.json` and ATIF `agent/trajectory.json`. The converter keeps original
assistant text, reasoning, tool calls and observations. It translates Claude Code input schemas into
function parameters. NVIDIA omits tool result IDs on the selected release. Consecutive results are
associated with parallel calls in recorded order where IDs are missing. A final call can end the episode
without a response. Evaluation metadata and reference patches stay outside the chat.

The example renderer preserves recorded reasoning once and inserts the usual empty Qwen3.5 thinking
block for turns without reasoning. This applies only to this example. The critic uses token targets with
γ = λ = 1 and retains complete turns up to 131,072 tokens. The initial experiment uses one epoch,
batch size 256, validation every 15 steps and checkpointing every 25 steps. Validation also runs
before training, and the final step triggers both validation and checkpointing.
