# Phase 0 decisions · 2026-12-01

1. **Anchor the baseline at `9a997fa` (`v0.7.2-baseline`).** The driver's source manifest comparison ties this snapshot to the archived run. The training process's original Git HEAD and dirty flag are unknown.
2. **Extend the existing checkpoint payload.** New trainer saves include optional run provenance alongside the five existing fields. Git discovery is time-bounded and a failed lookup records `unknown`. Reads of legacy payloads expose absent provenance as `None`.
3. **Use equal frame weights for energy and equal component weights for force.** Report six independent stress components first. Retain the nine-entry trainer/selection definition for the archived comparison. On test the six-component result is 0.15460430 GPa and the nine-entry result is 0.12127606 GPa. Both reductions use the same predictions. [Metric definitions](docs/PHYSICS_CONTRACT.md)
4. **Keep external inputs out of Git.** Store full trajectories, split files, third-party source archives in `references/`, and binary checkpoints outside version history. Retain paths, frame indices, digests and small text reports. The tracked 32-frame example is the sole Li trajectory example.
5. **Use the training mean for the constant baseline (PASS).** The mean training E/N is −1.7065599113 eV/atom. Its test MAE of 0.11020011 eV/atom reproduces the archive. Centering on the test mean yields 0.10318975 eV/atom and resolves the driver’s earlier 0.103190. Keep this optimistic value labelled as a diagnostic because it uses test labels to fit the predictor.
6. **Close M0 (PASS).** The tool at `11458bc` and the driver’s independent harness using `src/` and `CachedNeighborGraph` agree on the archived test energy, force and nine-entry stress at the reported precision. The measured JSON records all three split digests. Its requested graph settings describe the arguments supplied by the tool. [Measured results](reports/reproduction_metrics.json)

## Limits of the freeze

- **INCONCLUSIVE** — PLAN §4 asks to verify training settings from the checkpoint. Its five keys cannot establish seed, training skin, backend, loss weights/unit, effective precision or original Git state. The archived command and timing summary give the reported settings.
- **BLOCKED** — No exact environment lock exists for the original training run. The archive README and measurement report identify the software versions used for the two executions.

## Comparison with v0.7.0

A source diff from `fae0c37` to `9a997fa` shows the same model constructor, dense/sparse forward, energy/force/stress derivative, config reconstruction, five-key save layout and data splitter/label loader. The training cache gained an optional NumPy neighbor builder and precision guard for the smaller default training skin. The training loop gained explicit stress residual units, common loss coefficients, full-batch stress supervision, gradient clipping control and TF32 control. The archived launch explicitly selected the 0.5 Å skin and sparse backend.
