# Fully privileged SWE-bench Verified critic

This experiment uses [normalized mini-SWE-agent trials](https://huggingface.co/datasets/tarsur385/swev-trm-trajectories-25models),
[code locations](https://huggingface.co/datasets/adityasoni17/SWE-bench_Verified-code-search)
and [reference patches and tests](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified).
The critic reads the actor name, public release date, average resolve rate, and reference information at the end of
the initial user message. The rate uses all labeled attempts by that actor, including validation outcomes.
Treat this as a privileged experiment. The model has access to aggregate information about held-out labels.

The original issue split is preserved. Exclude the two duplicated GPT-5.2 high and Codex collections, and skip
transcripts without an initial issue prompt. The three held-out models are Qwen3-Coder-480B-A35B-Instruct,
Kimi K2 Thinking and MiniMax M2. Training includes MiniMax M2.5 High and Kimi K2 Instruct, so the holdout
tests model versions and does not guarantee unseen model families.

The two seen validation models are Claude 4 Opus and GPT-5.1 Medium. In the original run, both groups shared 94 seen issues
and 94 unseen issues. A seen model and seen issue in validation form a new pair. Each pair has one attempt.
The seen-model panels have 188 examples each, and the held-out-model panels have 282 each.
Split by issue before constructing the composite `issue|actor` lookup key.
The 7,868 training examples give 123 steps per epoch at batch size 64, or 369 updates in three epochs
at a constant learning rate of 2e-6.

The converter preserves each assistant message, including visible thoughts and commands, as text.
The renderer supplies an empty thinking header. Only assistant outputs contribute to the value loss.

## Prepare and train

Follow the [shared setup](../README.md#run-an-example) with a Qwen3.5-4B critic.

```bash
export PYTHONPATH=examples
EX=examples/offline_critic/swe_verified_trm
uv run python "$EX/prepare.py"
uv run platoon-critic train "$EX/train.yaml"
```

Keep `examples` on `PYTHONPATH` during preparation as the converter reuses SWE-smith's formatting helpers.
The default directory is `/tmp/platoon-critic/swe-verified-trm`. For a custom `--out`, update the
split paths in [train.yaml](train.yaml) and export `SWE_VERIFIED_TRM_PRIVILEGED_INFO=/path/to/privileged.json`
pointing at the generated map. To prepare from local files, pass `--source` with a directory containing
`train.json`, `val.json`, `tasks.parquet` and `locations.parquet`. The [converter](prepare.py) lists
the corresponding upstream filenames in `FILES`.

The 131,072-token budget includes the privileged prompt. Overlong trials retain complete turns only.
The config runs three epochs with validation at initialization, every 30 updates and at the end.
