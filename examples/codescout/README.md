# CodeScout: code localization with PPO

Trains an agent to find the files, classes and functions an issue asks to change
([CodeScout](https://arxiv.org/abs/2603.17829)), with CISPO and a turn critic. The environment is platoon's Harbor
service, so the dataset is a directory of tasks, and `platoon-critic` is configuration alone.

| File | What it is |
|---|---|
| `train.yaml` | CISPO with a turn critic |
| `cispo_codescout_32x8.yaml` | Group baseline with eight attempts per task |
| `cispo_critic_codescout_256x1.yaml` | Token critic with one attempt per task |
| `eval.yaml` | SWE-bench Verified with 15 turns and 128K context |
| `eval_codescout_verified.yaml` | SWE-bench Verified with the training limits of six turns and 42,048 tokens |
| `make_tasks.py`, `user_prompt.j2` | Write the 39,287 issues of `adityasoni17/SWE-smith-py-code-search` as Harbor tasks |
| `score.py` | The reward, which each task's `tests/test.sh` computes |
| `harness/` | The agent: an OpenHands SDK agent with a terminal and a `localization_finish` tool, at most 6 turns |
| [`../custom_renderers`](../custom_renderers/README.md) | `qwen3_instruct_exact`, under which an episode's turns train as one row |

## Set up, once

The commands run from the repository root, after `uv sync`.

1. **An image** with git, ripgrep, tmux, bash and python3, on glibc: one for all tasks, since each task clones its own
   repository.
2. **The site profile** (`~/.config/platoon/site.yaml`, or the file `$PLATOON_SITE` names) names the container runtime
   and where the harness's toolchain is kept
   ([Write the site's profile](https://github.com/ApGa/platoon/blob/main/docs/how-to/clusters.md)):

   ```yaml
   cache: /shared/<user>/platoon-cache
   provider: singularity
   provider_options:
     binary: apptainer               # for an image that Apptainer built
     rootfs_layout: fuse-overlay     # the image is extracted once per node, and every sandbox shares it
     scratch_root: <node-local scratch>/platoon-sandboxes
   ```

3. **Prepare the tasks** under `/tmp/platoon-critic/codescout/tasks`. For a subset, add `--limit 1000`.
   On multiple hosts use a shared `--output` directory and set `service_kwargs.dataset_dir` in the
   corresponding YAML to the same path.

   ```bash
   uv run python examples/codescout/make_tasks.py --image /path/to/image.sif
   ```

4. **The toolchain and the tokenizer**, on a node with network access:

   ```bash
   export PYTHONPATH=examples      # the config imports custom_renderers
   uv run platoon prepare examples/codescout/train.yaml
   ```

## Train

Set `TINKER_API_KEY` and start the actor and [critic](../../README.md#the-critics-server).
The group baseline only needs the actor.

```bash
export PYTHONPATH=examples
uv run platoon train examples/codescout/train.yaml
```

The run writes to `/tmp/runs` by default. Set `log_path=<dir>` on the command line to keep logs on persistent storage.

## Evaluate

`make_tasks.py` also writes evaluation tasks, such as SWE-bench Verified's 500 issues, whose base commits they check out:

```bash
uv run python examples/codescout/make_tasks.py --image /path/to/image.sif --output /tmp/platoon-critic/codescout/verified_tasks \
  --dataset adityasoni17/SWE-bench_Verified-code-search --split test
```

Run the evaluation against the actor. Set `inference.model_path` to a sampler checkpoint to evaluate
saved weights. Both evaluation recipes omit the turn bonus.

```bash
PYTHONPATH=examples TINKER_BASE_URL=http://127.0.0.1:10613 uv run platoon eval examples/codescout/eval.yaml
```

## How a rollout runs

1. platoon starts a sandbox from the image, and the task's healthcheck shallow-clones the issue's branch from GitHub
   into the working directory. A clone that fails is tried again; a rollout whose clone keeps failing is not trained.
2. The agent searches the repository and submits its locations with `localization_finish`, which ends the episode. The
   runner writes them, with the number of turns, to `/tmp/platoon-codescout/result.json`.
3. `tests/test.sh` scores that file in the same sandbox: file F1 + module F1 + entity F1, plus 1 for finishing in
   exactly 4 turns, so 0 to 4. An episode that does not finish scores 0; one whose runner failed is an error, which
   does not train.
4. `platoon_critic:Tags` puts the reward on the rollout's last turn, and the PPO hook credits every turn from it.
