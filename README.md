# platoon-critic

Train a critic on recorded agent rollouts or alongside a policy using [Platoon](https://github.com/ApGa/platoon).
See [offline critic training](#offline-critic-training) for standalone training. In online PPO, each step works as follows.

1. platoon collects the step's batch, its stale and failed groups dropped;
2. the critic, trained through the step before, values the batch; GAE turns its rewards into advantages, whitened over
   the batch;
3. the policy and the critic train on the batch at the same time, each on its own Tinker server, and the step ends
   once both have.

It is three extensions of platoon:

- **`platoon_critic:PPOHook`**, a step hook that owns the critic. It adds the PPO transform to the trainer's batch
  transforms, awaits the critic's training as each step ends, and saves and restores the critic with the run's
  checkpoints.
- **The PPO transform**, the batch transform that credits each step's batch (2 above) and starts the critic's
  training on it.
- **`credit: platoon_critic:Tags`**, a credit estimator that computes nothing: as each group settles, it tags each row
  with its place in its trajectory, which the transform, seeing plain datums, needs to run GAE across a trajectory's
  rows.

The critic is a model of its own, on a Tinker server of its own that serves a critic and nothing else (miles'
`serve_tinker.py --tinker-model-role critic`, for one).

## Local setup

```bash
git clone https://github.com/adityasoni9998/platoon-critic.git
cd platoon-critic
uv sync
```

`platoon-critic` 0.1 requires platoon 0.7.2 with its `tinker` extra (`platoon[tinker]==0.7.2`): it builds on platoon's
experimental credit and step-hook APIs (`platoon.experimental`) and on the `rl` trainer's batch transforms, which a
minor release may change. It also pins the Tinker SDK (`tinker==0.40.1`) and `tinker-cookbook==0.3.0`, the versions it is
tested with. `uv sync` installs these dependencies, the local CLI and the test tools.

## Use it

```yaml
environments:
  - ...                                   # any environment and harness
    credit: platoon_critic:Tags
    credit_options: {reward_mode: turn}
train:
  num_minibatches: 1                      # required: the transform credits the step's whole batch at once
  num_microbatches: 1
  workflow_config:
    group_size: 1                         # PPO needs no group: one rollout per task
    rollout_isolation: process            # recommended: see Limitations
trainer_options:
  hooks:
    - hook: platoon_critic:PPOHook
      options:
        critic: {url: http://<node>:10614}
        gamma: 0.99
        actor_lambda: 1.0
        value_granularity: turn
        whitening: turn
        warmup_steps: 15
```

The hook's options:

| Option | Type | Default | Meaning |
|---|---|---|---|
| `critic.url` | str | required | The critic's server |
| `critic.base_model` | str \| None | `null` | The model the critic starts from (`null`: the run's `train.model_name`) |
| `critic.api_key` | str \| None | `null` | The server's Tinker API key (`null`: `TINKER_API_KEY`) |
| `critic.learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay`, `grad_clip_norm` | float | `5e-6`, `0.9`, `0.95`, `1e-8`, `0.017`, `1.0` | Adam's settings for the critic's optimizer steps |
| `critic.num_minibatches`, `critic.epochs` | int | `4`, `1` | The critic's optimizer steps on each step's batch: `num_minibatches × epochs` |
| `critic.loss` | `mse`, `bce` or `hl_gauss` | `mse` | BCE requires returns in [0, 1]. Set `critic.value_clip` to `null` for either classification loss. |
| `critic.prediction_token_ids` | list of two integers or `null` | `null` | For LM-head BCE, the negative and positive token IDs, in that order. Leave unset for the usual value head. |
| `critic.proximal_beta` | nonnegative float | `0.0` | [PAC](#pac-critic) weight on pre-update probabilities. Positive values require BCE. |
| `critic.vmin`, `critic.vmax` | floats | `-0.1`, `1.1` | Outer edges of the HL-Gauss bins. The interval must cover all weighted returns. |
| `critic.sigma` | positive float or `null` | `null` | Gaussian standard deviation. With `null`, Miles uses 0.75 times the bin width. |
| `critic.value_clip` | float \| None | `0.2` | PPO's value clipping around the values used to compute advantages. Set to `null` to disable clipping. |
| `critic.init_from` | str \| None | `null` | A saved critic whose weights a new run's critic starts from, such as an offline one ([Offline critic training](#offline-critic-training)); a resume restores the run's own |
| `gamma` | float | `1.0` | The discount, applied once per decision: per action token under a token critic, per turn under a turn critic |
| `actor_lambda` | float | `1.0` | GAE's lambda for the policy's advantages |
| `lambda_schedule` | `constant` \| `length_adaptive` | `constant` | `length_adaptive`: each trajectory's own lambda, `1 - 1 / (lambda_alpha × L)` clipped to [0, 1], where L is its number of decisions ([VAPO](https://arxiv.org/abs/2504.05118)'s) |
| `lambda_alpha` | float \| None | `null` | Required under `length_adaptive`, refused otherwise. Scale it to what L counts: VAPO's `0.05` is for tokens; a turn critic with trajectories of about 30 turns needs about `2` for a lambda of 0.98 |
| `critic_lambda` | float \| None | `null` | GAE's lambda for the critic's value targets, decoupled from the actor's (any value in [0, 1]; VAPO uses `1.0`, Monte Carlo targets). `null`: critic and actor share the same lambda in GAE |
| `value_granularity` | `token` \| `turn` | `turn` | What the critic values: every action token, or each turn once, at its first action token |
| `whitening` | `token` \| `turn` \| `none` | `turn` | Whiten the advantages over the step's batch, over its action tokens or its turns (a turn critic only) |
| `warmup_steps` | int | `0` | The run's first steps train the critic alone: their advantages are 0, so the policy's step takes no update and publishes nothing |

The estimator's option (`credit_options`): `reward_mode`, `terminal` (the default: the trajectory's reward on its last
call) or `turn` (the rewards its spans name; [Turn rewards](#turn-rewards)).

The hook refuses, as the run builds it (exit 78): a trainer other than `rl`, `train.num_minibatches` or
`train.num_microbatches` other than 1, `train.stale_filter: datum` (it would drop part of a trajectory), and a config
without an entry credited by `platoon_critic:Tags`. For each entry credited by `platoon_critic:Tags`, it also refuses what
changes the rows between tagging and the transform, which judges them by the advantages the converter loaded (each
action token its trajectory's reward) rather than PPO's:

- `filter_errors: true`, platoon's default: set `filter_errors: false` in `train.workflow_config`, the entry's
  `workflow_config` or a `workflow_kwargs`. Error filtering masks the error calls of every trajectory rewarded above
  0, and drops a row left without an action token, with the decisions and rewards it was tagged with;
- `subagent_datum_keep_probability` below 1, which samples out rows of a subagent's trajectory and leaves gaps in it;
- a `group_admission` other than `all`: `informative` would reject every failed rollout of a group of one.

The estimator refuses a config without the hook.

## How a step is credited

Under one minibatch of one microbatch, the `rl` trainer runs its batch transforms once per step, on the step's whole
batch, after it has dropped the stale and failed groups and before the policy's update. The PPO transform then:

1. **Trajectories.** Groups the batch's rows by their trajectory tag and orders them, so that a trajectory that
   trains as several rows (a prefix break, or a context compaction that starts a new training sequence) is one
   sequence of turns again, one per model call. A compaction's summary call is a turn like any other.
2. **Critic forward.** One forward over the batch's rows. The critic is the one trained through the step before:
   the hook awaits each step's critic round before that step ends.
3. **GAE.** Advantages and value targets per decision, a turn's reward on its last decision and 0 after a
   trajectory's end, then whitening over the batch. During the critic's warmup the advantages are 0, so the policy's
   step takes no update (`batch/skipped_optimizer`) and its version does not move: nothing goes stale.
4. **Critic training.** Starts the critic's round, `num_minibatches × epochs` optimizer steps on the batch, in the
   background: it runs on the critic's server while the policy updates on its own.
5. **Rows.** Returns copies of the batch's rows with their advantages and without the tags. Rows without tags pass
   unchanged: those of entries PPO does not credit, in a mixture, and those of an unscored agent, whose advantages
   the estimator set to 0 (Platoon's converter normally skips unscored agents).

As the step ends, the hook awaits the critic's round before the step publishes, so both models finish training on
the batch before the next step is credited, and a checkpoint saves them as a pair.

## Turn rewards

Under `reward_mode: turn`, a trajectory's rewards are the ones its spans name, in platoon's own format: a program or
reward processor writes them into its `misc["spans"]`, as `[{"calls": [completion_id, ...], "reward": 0.3}, ...]`.
Each reward goes on the last of its span's calls, and the trajectory's own reward is not added; a span whose reward is
None adds nothing. A trajectory that names no spans falls back to its own reward, on its last call.

Every reward is discounted with the one `gamma`. Discounting parts of a reward with gammas of their own (a gamma of 0
for a turn's immediate reward, say) is not built: with one value per decision it is exact only at lambda 1, since at
lambda < 1 GAE bootstraps from the next decision's value, which counts the next turn's own parts too. It needs a
critic with a value head per part.

## Checkpoints and resume

With each full checkpoint platoon saves, the hook saves the critic, weights and optimizer state, after its round on the
step's batch, and records the saved state's path in the checkpoint's row (`loop_state.platoon_critic`): the policy and
the critic of the same step. A resume restores the critic from that path as the run launches, and the run stops there if
it cannot. A checkpoint past step 0 that names no critic, such as that of a run trained without the hook, is refused (exit
78): the policy would train on the advantages of a new critic, whose warmup may be over. The groups a
checkpoint keeps are credited when a step trains them, with the restored critic, and the critic's warmup counts the
run's steps, so a resume does not repeat it.

## The critic's server

A server that serves a critic alone runs on GPUs of its own, beside the policy's. With miles, on one node: start the
policy's server, wait for its `/health`, then start the critic's with `--tinker-model-role critic --critic-num-nodes 1
--critic-num-gpus-per-node <n>` and a Tinker port of its own, and name that port in `critic.url`. Each server runs in
a container and Ray cluster of its own, on its own GPUs.

Neither the policy's session nor the critic's is ended as a run ends: a server that serves one model keeps a finished
or failed run's model until the session's lease runs out (miles-tinker's is ten minutes). A restarted run asks each
server again after each refusal, for up to 20 minutes, so it waits that out; to start at once, restart the servers
first.

## Metrics

Each step's PPO metrics are logged with it, under `ppo/` (`train/ppo/` in W&B, where platoon logs a step's):

| Metric | Meaning |
|---|---|
| `old_values_*`, `returns_*` (`mean`, `std`, `min`, `max`) | The critic's values and its value targets, over the positions it regresses |
| `raw_advantages_*`, `normalized_advantages_*` | The advantages before and after whitening, over what whitening counts |
| `explained_variance` | `1 - Var(returns - values) / Var(returns)`: a constant predictor scores 0 for varying targets. A constant offset in predictions leaves this metric unchanged |
| `warmup` | 1 for a step of the critic's warmup |
| `trajectories`, `turns` | What the step credited |
| `critic_forward_seconds`, `credit_seconds` | The critic's forward, and the whole credit (forward, GAE and whitening), during which the trainer's event loop waits |
| `critic_value_loss`, `critic_value_clipfrac` | Mean squared error (clipped when enabled) and, with clipping, the share of values that moved further than `value_clip` |
| `critic_bce` | Mean binary cross-entropy across training minibatches when `critic.loss` is `bce` |
| `critic_hl_gauss` | Mean categorical cross-entropy across training minibatches when `critic.loss` is `hl_gauss` |
| `critic_optimizer_steps`, `critic_train_seconds`, `critic_optim_*` | Its optimizer steps, its time, and the server's optimizer metrics |

For a binary terminal reward and `gamma: 1.0`, a BCE critic estimates the probability of success given the
prefix. The client selects the loss on both scoring and training calls. Use the same `critic.loss` when
loading a checkpoint because the two losses share the same scalar head but interpret its output differently.
For offline training, set these options under `ppo.critic`. For online PPO, use the hook's `critic` options.

### BCE with the pretrained LM head

Start a full-training Miles critic with `--tinker-critic-head lm` and tensor parallel size 1.
Merge this fragment into the offline config. For online PPO use the same `critic` settings in the hook.

```yaml
ppo:
  critic:
    loss: bce
    value_clip: null
    prediction_token_ids: [15, 16]  # "0" and "1" for Qwen3.5-4B and 9B
```

Check the IDs with the critic's tokenizer, encoding each label without special tokens. Keep their
order fixed across scoring, training and resume. The critic predicts `sigmoid(logit_1 - logit_0)`
at the existing value positions. It never inserts or samples label tokens. Both heads support
soft targets and PAC. To use a separate scalar head, omit both the server flag and the IDs.

Offline, choose `ppo.value_granularity` (`token` or `turn`) independently of the head. Set
`critic_pretrain.privileged_info` to a provider for an optional instruction or reference in the
first user message. This adds the text once per trajectory, even for token-level values.

### PAC critic

[Proximal Actor-Critic](https://arxiv.org/pdf/2612.10857#page=4) smooths each BCE training target to
`(return + proximal_beta * old_value) / (1 + proximal_beta)`. Online PPO reuses the probabilities from
the forward pass for GAE. For binary terminal rewards, merge these settings into the PPO hook's options.

```yaml
critic:
  loss: bce
  value_clip: null
  proximal_beta: 3.0
  num_minibatches: 1
  epochs: 2
gamma: 1.0
actor_lambda: 0.9
critic_lambda: 1.0
value_granularity: token
whitening: token
```

Both updates use the same targets. On the first update, when predictions equal the old values, smoothing
only rescales the BCE gradient. The second update pulls predictions toward the original probabilities.
Only training BCE uses smoothed targets. Actor advantages, MSE, explained variance and validation BCE
use the original rewards or returns.

### HL-Gauss critic

Start the Miles critic server with `--tinker-critic-num-bins 101`. For offline training, add the following
to the existing critic configuration.

```yaml
ppo:
  critic:
    loss: hl_gauss
    value_clip: null
```

The default support leaves room for smoothing around binary outcomes. Each bin gets the Gaussian probability
mass within its edges, normalized over the support. The critic returns the predicted mean to GAE. Keep the
bin count and support unchanged when loading a checkpoint. Scalar MSE and BCE checkpoints require the
default single-output server.

## Offline critic training

`platoon-critic train` trains on recorded rollouts from any agent. For a complete recipe,
see the [offline examples](examples/offline_critic/README.md). To use your own Harbor directories,
save the following YAML as `train.yaml` and point the paths and URL at your data and critic server.

```yaml
dataset:
  train_paths: [/tmp/platoon-critic/train]
  validation_paths: [/tmp/platoon-critic/val]    # optional
ppo:                                      # the PPO hook's options
  critic: {url: http://127.0.0.1:10614, base_model: Qwen/Qwen3-4B-Instruct-2507, num_minibatches: 1, value_clip: null}
  gamma: 1.0
  critic_lambda: 1.0
critic_pretrain:
  renderer_name: qwen3_instruct           # the policy's
  max_tokens: 32768
  batch_size: 64
log_path: /tmp/runs
stats:
  experiment_name: offline-critic
  trial_name: my-critic
  wandb: {mode: disabled}
```

Set `TINKER_API_KEY` in your environment, then run

```bash
uv run platoon-critic train train.yaml
```

**The data** is directories of rollouts as [Harbor](https://github.com/harbor-framework/harbor) writes them (a job's
trials). Each rollout is a directory: its `result.json`, whose verifier reward (`dataset.reward_key`, `reward`) is the
outcome, a number, and its `agent/trajectory.json`, in ATIF. Every rollout in `validation_paths` is validated on;
whether a task also has rollouts in `train_paths` is not checked. A rollout is left out, and counted in the log by the
reason, when it has no reward or one its result marks invalid (`reward_valid`), or when its trajectory is missing,
continued in another file, has subagents, or holds images.

**Rendering** runs in worker processes (`render_workers`) using `build_supervised_example`.
For a custom renderer, check that the prompts and assistant spans match those produced online with
`build_generation_prompt`. Platoon's `chat_template` renderer and its presets
(`qwen3_6_preserve_thinking`) have no `build_supervised_example` and cannot be used. Recorded reasoning
(`reasoning_content`) goes to the renderer as a thinking part; tinker-cookbook's Qwen renderers leave earlier turns' out
unless `renderer_kwargs` sets `strip_thinking_from_history: false`.

**Privileged information** is optional. Set `critic_pretrain.privileged_info` to an importable
`module:function` taking the Harbor `task_name`. The function returns a string or `None` to leave the prompt unchanged.
For actor metadata, use a composite task name such as `issue|actor` and split it in the function.
Group the original issues before making composite keys to avoid accidental overlap.
Keep the rollout's own submission, test results and reward out of this lookup. In both training and validation,
the renderer appends the text inside `<privileged_information>` tags to the first user message before any assistant
action. The text counts toward `max_tokens` and receives no loss. A missing initial user prompt with supplied text
raises an error. See the [SWE-smith example](examples/offline_critic/swe_smith/README.md#privileged-critic).

**The value targets** are a rollout's discounted outcome at every turn (`critic_lambda` 1) or GAE's. Context an agent
copied from an earlier trajectory is read but not valued. A trajectory longer than `max_tokens` keeps its first turns,
with the targets of the whole trajectory (`overlong_trajectories: truncate`), or is left out (`drop`, required under
`critic_lambda` below 1).

**The options** under `ppo` are the PPO hook's ([Use it](#use-it)), with its defaults, except that `critic_lambda`
must be set; those of the actor alone (`actor_lambda`, `lambda_schedule`, `whitening`, `warmup_steps`) have no effect.
[The offline config](src/platoon_critic/offline/config.py) documents the other options.
Keep `TINKER_API_KEY` and `WANDB_API_KEY` in environment variables. Keys embedded in YAML appear in
the saved run config and can also be logged to W&B.

**A step** trains the critic on `batch_size` trajectories as a PPO run's step does, with `num_minibatches` x `epochs`
optimizer steps. With `critic_lambda: 1.0`, `value_clip: null` and `proximal_beta: 0.0`, training skips the separate
forward pass. To experiment with PAC offline, set `ppo.critic.proximal_beta` above zero with BCE. This adds one
forward pass per batch to obtain the old probabilities, shared across all critic epochs.

**The metrics** of a step are logged under `train/ppo/`, with the [names](#metrics) they have in a PPO run:
`explained_variance`, `old_values_*`, `returns_*`, `critic_value_loss`, `critic_optim_*`, `trajectories`, `turns`.
Those of the validation rollouts are logged under `val/ppo/` with the same names, before the first step, every
`eval_every` steps and after the last; their `critic_value_loss` is the mean squared error over the value positions. An
`old_values_std` near 0 is a critic that predicts one value for all, and `truncated` is the share of the rollouts cut to
`max_tokens`.

With `ppo.critic.loss: bce`, validation also logs `val/ppo/critic_bce` over the same positions as MSE. Training
computes BCE from logits. Validation uses the probabilities returned by the critic and floors each probability
at `1e-12` before taking its logarithm so saturated predictions give finite losses.

HL-Gauss validation reports MSE and explained variance using the predicted scalar values. Only training logs
`critic_hl_gauss`.

With multiple validation paths, each directory also gets `val/ppo/<directory>/critic_value_loss`,
`val/ppo/<directory>/explained_variance` and, for BCE runs, `val/ppo/<directory>/critic_bce`. Each uses that
directory's valued positions. Constant targets have undefined explained variance, so only losses are logged for that split.
If directory names collide, the labels are `path_0`, `path_1` and so on.

**Checkpoints** are saved on the critic's server every `save_every` steps and after the last, each a row of
`<run directory>/checkpoints.jsonl`. The same command resumes from the last one, at the rollout it had come to; an
interrupt saves one first. To start a PPO run from a trained critic, give its `critic_path` as that run's
`critic.init_from`, on a server with the same checkpoint directory, with the same model, `gamma`,
`value_granularity` and renderer.

## Examples

Run from the repository root after `uv sync`. Set `TINKER_API_KEY` in the environment and start the
servers required by your example. The YAML files use localhost ports 10613 for the actor and 10614
for the critic. Change the URLs to match your servers.

| Example | What it runs |
|---|---|
| [Number Search](examples/number_search/README.md) | Four-step smoke test, CISPO with a group baseline or a learned critic, and evaluation |
| [CodeScout](examples/codescout/README.md) | Code localization on SWE-smith and evaluation on SWE-bench Verified using Harbor sandboxes |
| [Offline critic](examples/offline_critic/README.md) | Critic pretraining on Nebius, RST, SWE-smith, Open-SWE-Traces and SWE-bench Verified TRM |
| [Custom renderers](examples/custom_renderers/README.md) | Qwen3 Instruct and Qwen3.5 without thinking, shared across examples |

For a short PPO run with both servers available, use

```bash
uv run platoon train examples/number_search/ppo_number_search_smoke.yaml
```

Training logs default to `/tmp/runs`. For persistent runs, pass `log_path=/path/to/runs` and keep the
server checkpoint storage available. Give independent runs distinct `stats.trial_name` values.
W&B is disabled by default. To enable it, authenticate and pass `stats.wandb.mode=online` and
`stats.wandb.project=my-project`. Set `stats.wandb.entity` if your project requires a team.

## Test it

```bash
uv run pytest
```

The CPU tests exercise `src/platoon_critic` using local fixtures and stand-in clients. They cover PPO credit
assignment, GAE, critic training, checkpoints, offline data loading, token alignment, metrics and resume.
They require no example data, live Tinker server or GPU.

## Limitations

- **The trainer's event loop waits while a step is credited.** A batch transform is synchronous, so the critic's
  forward and GAE run on the trainer's event loop, and building the critic's training inputs runs there too. On 512
  long SWE trajectories that is about two minutes a step (forward ~100 s, GAE 8–13 s, the critic's inputs ~19 s).
  Under `rollout_isolation: inprocess`, platoon's default, every rollout pauses meanwhile, which the hook warns of;
  under `process` only the trainer's own dispatch and collection do. The fix, to come: async batch transforms in
  platoon, or crediting from the step's async collection, with GAE and the critic's inputs built in a process pool.
- **One minibatch of one microbatch per step** for the policy: one optimizer update per step, the batch sent in one
  forward-backward request. The critic keeps its own `num_minibatches × epochs` optimizer steps.
- **platoon's internals.** The transform relies on the `rl` trainer's batch transforms (`BatchTransform`, and the
  trainer's `batch_transforms` list), which are not part of platoon's experimental API; the 0.7.2 pin keeps them.
- **`checkpoint.keep_recovery` deletes the policy's old recovery checkpoints, not the critic's.** Recovery
  checkpoints are off by default (`checkpoint.recovery_every: null`). With `recovery_every` set, the hook saves the
  critic with each recovery checkpoint too, as it does with every full checkpoint; `keep_recovery` then deletes all
  but the newest few of the policy's, and the critic's saves of the deleted ones stay on the critic's server, a full
  critic and its optimizer state each. Training and resume are unaffected (a resume starts from a checkpoint platoon
  keeps, whose critic is saved), but the saves accumulate: delete them by hand, or leave `keep_recovery` unset.
- **One critic per run.** Entries credited by `platoon_critic:Tags` share the hook's critic, and are whitened together.
- **Not built yet:** discounting parts of a reward with gammas of their own ([Turn rewards](#turn-rewards)); writing
  each turn's values, targets and advantages to the run directory.
