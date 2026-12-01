# Changelog

## v0.7.0 — richer invariants and sparse execution

- Added species-conditioned Gaussian radial shell features `[N,K,R]`, using the existing neighbor-species embedding table.
- Added traceless second-order angular moments and their Frobenius Gram invariants, complementing first-order direction Gram features.
- Added ASE periodic sparse edge-list backend (default) with cutoff+skin graph caching; retained dense reference backend for parity tests and ablations.
- Added dense/sparse energy-force-stress parity, rotation and permutation tests.
- Added Lean `QuadrupoleInvariant` abstract Gram-preservation theorem; concrete tensor implementation is covered numerically, not end-to-end formalized.
- Old checkpoints remain loadable: missing v0.7 feature flags select the pre-v0.7 architecture.


## v0.6.9 — repository reorganisation

- Layout split by role: `tools/` (dataset preparation, MatterSim comparison, source patch),
  `scripts/` (install, benchmark environment, PowerShell acceptance) and `proof/` (all Lean:
  `APUF/`, `APUF.lean`, `lakefile.lean`, `lean-toolchain` and the elan/cache helpers).
- `proof/setup_apuf_lean_cache.sh|ps1` and `scripts/setup_apuf_benchmark_env.sh` /
  `scripts/finetune_mattersim.sh` no longer hardcode a version directory (they pointed at
  `APUF-Lite-v0.6.1`/`v0.6.4`, so they failed on any later release).
- The bundled MatterSim source archive (`references/mattersim-source.tar.gz`) is gone from the
  tree; the benchmark runs against the installed `mattersim` package and the setup script now
  fails with an explicit message instead of a tar error when the archive is absent.
- Legacy material leaves the project tree entirely: the pre-0.5 `APUFLite` proofs, the
  superseded design notes and the pre-0.6.5 run artifacts now live outside the repository as
  `old/APUF-Lite-legacy-0.6.9/{lean-legacy,docs-archive,results-archive}`, still reachable in
  git history.
- Root now holds only the entry points: `train_apuf.py`, `onekey_test.sh`, `README.md`,
  `CHANGELOG.md`, `VERSION`, the Lake files and the source/test/benchmark trees.
- `benchmarks/compare_chgnet_scratch.py` added: size-matched CHGNet trained from scratch on
  the same split and structure budget, for the three-way comparison in
  `docs/MODEL_COMPARISON.md`.
- `README.md` rewritten around layout, install, train, measure and the measured table.

## v0.6.8 — size-matched MatterSim comparison

- `benchmarks/compare_mattersim_scratch.py`: size-matched M3Gnet (75,593 parameters, no
  pretrained weights) trained from scratch with MatterSim's own loop, same split files and
  structure budget as APUF, reporting test E/F/S MAE, parameter count, wall time and the
  constant-predictor baseline.
- `train_apuf.py` records the trainable parameter count in `training_timing.json`.

## v0.6.7 — radial scalars on by default

- `radial_scalars=True` is the constructor and CLI default; `--no-radial-scalars` reproduces
  v0.6.5 exactly. Checkpoints record the mode and `code_version`.
- Measured at equal budget (10 epochs x 1000 structures, batch 8, seed 42):

  | radial_scalars | E MAE (eV/atom) | F MAE (eV/Å) | S MAE (eV/Å³) |
  |---|---|---|---|
  | off | 0.1067 | 0.0527 | 0.0209 |
  | on | 0.0282 | 0.0306 | 0.0069 |

  Constant-predictor baseline on validation: 0.224 eV/atom.

## v0.6.6 — opt-in capacity flag

- `--radial-scalars`: K per-atom Gaussian-shell densities concatenated into the scalar readout.
  Default off in this release, so v0.6.5 numerics were unchanged. Motivated by the measured
  plateau on single-element data (`docs/CAPACITY_V066.md`).
- `train_apuf.py` prints a `[MODEL]` line with the parameter count.

## v0.6.5 — stress convention, profiling

- Stress convention made explicit and tested: `(1/V) dE/deps` in eV/Å³, tensile positive,
  matching ASE/extxyz labels (`docs/FORCE_STRESS_TRAINING.md`).
- `benchmarks/benchmark_apuf_invariant.py` gains a per-phase cost breakdown (inference vs
  `create_graph` training, with/without stress, optimizer) and a per-update cost model.
- Angular branch folds `1/|r|` into the pair weight: same function, fewer pair-sized
  intermediates (`docs/PROFILING_V065.md`). 8.78 → 6.97 ms/step at 32 atoms.
- Python 3.9 compatibility fixes (`statistics.correlation` removed, double-backward guard).

## v0.6.4 — training loop baseline (as received)

- Deterministic shuffled-cycle sampling without replacement.
- Effective batch 32 via gradient accumulation, one stress-labelled structure per batch.
- AdamW + ReduceLROnPlateau, normalized multi-task validation score for checkpoint selection.
- Tensor/label caching, precomputed periodic image shifts, device and throughput logging.
