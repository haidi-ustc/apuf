# results/ — generated outputs

`onekey_test.sh`, `train_apuf.py` and benchmark scripts write versioned
feedback, training timing, and performance logs here.

- `feedback-v<version>.md/.json`: versioned acceptance and limitation report.
- `APUF-Lite-v<version>-feedback.zip`: source and test evidence archive.
- `python_test.log`, `python_compile.log`, `lean_build.log`, `lean_cache.log`:
  validation evidence for the current run.
- `sparse_dense_benchmark.log`: dense/sparse phase timing. Read the hardware
  note at the top before interpreting the numbers.
- `training_smoke.log`: synthetic pipeline smoke, not DFT accuracy evidence.
- `training_timing.json`: generated after a real `train_apuf.py` run.
- `li_auto_split/`: sample split outputs; OneKey regenerates them.

Do not treat historical v0.6.8 accuracy or timing rows as v0.7.0 results.
