# results/ — generated outputs

Everything here is produced by `onekey_test.sh`, `train_apuf.py` or the benchmarks; nothing is
edited by hand.

- `feedback-v<ver>.{md,json}`, `APUF-Lite-v<ver>-feedback.zip` — acceptance summaries written by
  `onekey_test.sh`.
- `python_test.log`, `lean_build.log`, `benchmark_smoke.log`, `train_cli_help.log`,
  `data_split_smoke.log`, `gpu_diagnostics.log` — per-leg logs of the last acceptance run.
- `training_timing.json` — machine-readable summary of the last training run.
- `li_auto_split/` — split files written by `tools/prepare_dataset.py`.
- `archive/` — runs from v0.6.4 and earlier, kept for provenance.

`results/` is excluded from the release zip; the archive is repository history, not a
deliverable.
