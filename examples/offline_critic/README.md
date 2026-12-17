# Offline critic training

Each example prepares [Harbor rollouts](../../README.md#offline-critic-training) with an outcome in
`result.json` and an ATIF conversation in `agent/trajectory.json`. Training needs only a critic server.

| Example | Default data directory | Validation |
|---|---|---|
| [Nebius](nebius/README.md) | `/tmp/platoon-critic/nebius` | Held-out repositories |
| [Recursive Task Synthesis](terminal_agent_rst/README.md) | `/tmp/platoon-critic/rst` | Held-out task groups and one held-out actor |
| [SWE-smith](swe_smith/README.md) | `/tmp/platoon-critic/swe-smith-xml` | Matched Claude and GPT-4o attempts, optional privileged input |
| [Open-SWE-Traces](open_swe_traces/README.md) | `/tmp/platoon-critic/open-swe-traces` | Four actor, issue and repository combinations |
| [SWE-bench Verified TRM](swe_verified_trm/README.md) | `/tmp/platoon-critic/swe-verified-trm` | Seen and unseen policies crossed with seen and unseen issues, with privileged input |

## Run an example

From the repository root, choose one of the directories above. The following commands use Nebius.

```bash
uv sync
export PYTHONPATH=examples
EX=examples/offline_critic/nebius
uv run python "$EX/prepare.py"
```

Preparation uses the current Hugging Face datasets and the standard Hub cache. Set `HF_HUB_CACHE`
to relocate downloads. Check available space before starting. The full datasets can take tens of GB.
Use `--out /path/to/new-directory` to keep the conversion on persistent storage and update both
`dataset.train_paths` and `dataset.validation_paths` in the YAML. Reuse the same directories on resume.

Start a [critic server](../../README.md#the-critics-server) matching `ppo.critic.base_model`,
set `TINKER_API_KEY` and run

```bash
uv run platoon-critic train "$EX/train.yaml"
```

For Miles, allow at least `critic_pretrain.max_tokens` per GPU and set the server context one token
higher. Adjust `ppo.critic.url`, `critic_pretrain.batch_size` and `critic_pretrain.render_workers`
for your setup. Logs and checkpoint references default to `/tmp/runs`. The critic server stores
the weights. To enable W&B, see [logging options](../../README.md#examples).

The recipes use terminal outcomes with gamma and critic lambda both 1. Truncation keeps complete
assistant turns and their original targets. A rollout is skipped if its first assistant turn cannot fit.
The trainer logs aggregate validation metrics under `val/ppo/`. Multiple validation directories also
get `val/ppo/<directory>/critic_value_loss` and `val/ppo/<directory>/explained_variance`.
Explained variance requires nonconstant targets.

## Provide additional context

Set `critic_pretrain.privileged_info` to an importable `module:function`. Each rendering worker calls
the function with the rollout's `task_name` and appends the returned string to the first user message
inside `<privileged_information>` tags. Returning `None` leaves the prompt unchanged. This text is
masked and counts toward the token budget in both training and validation.

[SWE-smith](swe_smith/privileged.py) uses an issue ID to look up a reference fix.
[TRM](swe_verified_trm/privileged.py) uses `issue|actor` to include model metadata too.
Both use a JSON file loaded once per worker. Keep individual rollout outcomes out of the lookup.
