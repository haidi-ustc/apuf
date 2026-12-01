# Phase 0 decisions · 2026-12-01

1. **Anchor the baseline at `9a997fa` (`v0.7.2-baseline`).** The driver's source manifest comparison ties this snapshot to the archived run. The training process's original Git HEAD and dirty flag are unknown.
2. **Extend the existing checkpoint payload.** New trainer saves include optional run provenance alongside the five existing fields. Git discovery is time-bounded and a failed lookup records `unknown`. Reads of legacy payloads expose absent provenance as `None`.
3. **Pin aggregation before comparing results.** Energy and the training-mean constant use equal frame weights. Force uses equal Cartesian-component weights. Phase 0 asks for six independent stress components while the archived trainer averages nine tensor entries. The tool computes both from one evaluation. Only the nine-entry result has an archived comparison. [Metric definitions](docs/PHYSICS_CONTRACT.md)
4. **Keep external inputs out of Git.** Store full trajectories, split files, third-party source archives in `references/`, and binary checkpoints outside version history. Retain paths, frame indices, digests and small text reports. The tracked 32-frame example is the sole Li trajectory example.

## Limits of the freeze

- **INCONCLUSIVE** — PLAN §4 asks to verify training settings from the checkpoint. Its five keys cannot establish seed, training skin, backend, loss weights/unit, effective precision or original Git state. The archived command and timing summary give the reported settings.
- **INCONCLUSIVE** — The archive comparator implements the mean of per-frame E/N on train and records 0.11020 eV/atom on test. The supplied 0.103190 lacks its fitting definition. A difference attributable to evaluation-split centering needs confirmation from the driver's calculation.
- **BLOCKED** — The full split digests require the external files or a complete digest list. A complete environment lock requires the original training environment export. The provenance record contains the available fragments and documented versions. The placeholder reproduction JSON records the driver's earlier evidence pending execution of the new tool.
- **BLOCKED in the shared checkout** — The coding box mounts its Git metadata read-only and its local refs omit the supplied baseline tag. An isolated clone carries the s14 commit and a lightweight baseline tag at the driver-specified commit. An incremental bundle transfers s14 to a writable checkout with the baseline in its history.

## Comparison with v0.7.0

A source diff from `fae0c37` to `9a997fa` shows the same model constructor, dense/sparse forward, energy/force/stress derivative, config reconstruction, five-key save layout and data splitter/label loader. The training cache gained an optional NumPy neighbor builder and precision guard for the smaller default training skin. The training loop gained explicit stress residual units, common loss coefficients, full-batch stress supervision, gradient clipping control and TF32 control. The archived launch explicitly selected the 0.5 Å skin and sparse backend.
