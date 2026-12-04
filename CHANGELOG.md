# Changelog

## Unreleased — stage s24 V1–V3 stress audit follow-up (default off; v0.7.2 unchanged)

- V1: `--volume-basis` adds a per-element energy Σ_m w_em·m(v) for fully periodic frames, with v = V/N. The monomials are `v` = v/v0, `v2` = (v/v0)², `inv` = v0/v and `ln` = ln(v/v0); there is no constant term. Each takes a preset name or a comma list.
  - Presets: `audit` = v, v2, ln gives P = γ + α·v − β/v, the pressure family the s24 audit selected. `linear` = v gives constant P. `inverse` = inv gives P ∝ 1/v². `linear_inverse` = v, inv gives const + 1/v².
  - The weights start at zero. v0 is the mean V/N of the fully periodic training frames, or `--volume-basis-v0`.
  - Forces are unaffected, and the stress added is dE/dV·I. A non-positive volume per atom raises: the trainer checks every split before training, and the model raises on CPU or uses a device-side assert on GPU.
  - `src/volume_basis.py` gives the exact form, each monomial's pressure law and the audit (γ, α, β) mapping.
  - The checkpoint config records the canonical `volume_basis` and `volume_basis_v0`, and configs without them load as `off`. The provenance and the summary record the terms, the pressure per unit weight, v0 and how v0 was set, plus the active parameters added.
  - The draft name `cubic` (a·v/v0 + b·v0/v + c) is refused as withdrawn.
  - `off` registers no parameter.
- V2: `tools/stress_components.py` provides the hydrostatic/deviatoric/antisymmetric and diagonal/off-diagonal splits of the squared stress error, the diagonal and off-diagonal rms, top-1 %/5 % concentration and correlation with |σ_label| and N/V. It is exposed as `train_apuf.py --stress-components` (test metrics) and `diagnose_v071.py eval-ckpt --stress-components` (every group and graph config).
- V3: `tools/stress_label_probe.py` checks label self-consistency on the stiff tail, using labels only. It checks stress symmetry against the printed precision, and checks the energy–volume consistency of near-duplicate pairs (trapezoid along the (s, h) path; residual δσ_h = δ/ΔV) in |ΔV|/V bins, for the focus set vs the rest. An optional ratio to the model's stress error is reported.

## Unreleased — stage s24 S1–S3 throughput (no default change to numerics)

- S1: a persistent tensor cache (`src/tensor_cache.py`, `train_apuf.cached_make_cache`). Host-side `make_cache` items are stored under `results/tensor_cache/<sha256>/`, or under `--cache-dir`. The key covers the split path and SHA-256, frame ids, cutoff, skin, backend, builder, image range, dtype, digests of the builder code (`make_cache`, `get_labels`, `get_stress`, `host_volume_ok`, `load_ase_atoms`, `src/neighbors.py`) and the numpy/ASE/torch/MatterSim versions. A manifest records the key inputs and the items digest. Writes are atomic. `--no-cache` restores the in-memory build. A hit is bit-identical (`tests/test_tensor_cache.py`). The summary gains `tensor_cache`, and the log gains `[CACHE]` lines.
- S2: `--volume-guard hostside` is documented as the recommended setting (`docs/PERFORMANCE.md`). New near-degenerate tests cover V = 1.5e-12 (identical E/F/S in all modes) and V = 0.5e-12 (raises in sync and hostside). The default stays `sync`.
- S3: `--batch-frames` / `--no-batch-frames`, default the loop. `APUFInvariant.forward_frames` and `energy_force_stress_batch` run one forward and one derivative call over the batch's disjoint-union graph. `_forward_sparse` now delegates to `_sparse_atom_energies` with the same operations, and the bitwise loop test still holds. `optimizer_update(trace=...)` is for the replay only. `tools/replay_batched.py` is the float64 gate plus the float32 report. `tools/profile_step.py apuf --frame-path loop batched` adds the throughput arms.

## Unreleased — stage s24 I1–I4 infrastructure (`docs/STAGE_S24_PLAN_V2.md`; no default changes)

- I1 provenance: `tools/provenance.py` records git commit/dirty, Python, torch, CUDA build, driver, device name, TF32 and the full argv in `training_timing.json`, every `diagnose_v071.py` report, both comparator result JSONs, the three-model report and every new s24 tool.
- I1 export: `eval-ckpt --per-frame-out` adds signed stress residuals (nine, six-component, hydrostatic, deviatoric, deviatoric norm), label pressure, `model`, `frame_id` and `group` (manifest + `--card`), volume and density. Existing magnitude columns are unchanged. `tools/comparator_per_frame.py` writes the same columns from a saved MatterSim or CHGNet checkpoint.
- I1 checkpoints: the comparator scripts take `--save-checkpoint`. The three-model harness always passes it.
- I1 margins: `diagnose_v071.py seed-sd` / `tools/seed_sd.py` give the validation seed sd and the 2×sd margin. Test is refused.
- I1 fix: CHGNet's `loss_profile` record no longer overwrites the energy/force loss weights with unit strings.
- I2: `--volume-guard {sync,hostside,off}` (default `sync` = v0.7.2) on `train_apuf.py`. `train_apuf.optimizer_update` factors out the unchanged loop body. `tools/sync_census.py` provides a static and a dynamic census. `tools/profile_step.py` adds ordered frame ids, paired structures/s and atoms/s, per-phase timing for APUF and MatterSim, and the paired ratio. The summary reports `train_structures_per_second` and `structures_visited`, so a "step" is no longer misread as an update.
- I3: `tools/reference_loss.py` provides the framework-free reference loss. `tools/criterion_conformance.py` provides `conform` (value and dL/d(prediction) per framework) and `panel`/`terms`/`merge` (→ `results/s24/calibration.json`). The harness gains `--stress-weight-calibrated`.
- I4: `--envelope-decay` (default 2.0 Å = every earlier checkpoint) is saved as `decay` in the checkpoint config. Older checkpoints without the key load with 2.0.

## Unreleased — stage v0.7.3 infrastructure (plan v2 I1–I6; no model or default changes)

- I1: `tools/diagnose_v071.py grad-balance` reports per-term weighted gradient norms, cosines, F/S and F/E ratios, clip fraction and the implied equal-norm stress weight on a seeded train-only panel (`docs/GRADIENT_BALANCE.md`).
- I2: `train_apuf.py` logs per-epoch clip fraction and pre-clip norm and multiplier quantiles (`--clip-stats on|off`, observational; bit-identity test).
- I3: `tools/constant_baseline.py` gives train-constant denominators on named splits only. `eval-ckpt --per-frame-out` writes per-frame residual CSVs. `tools/group_bootstrap.py` gives paired CIs that resample the split builder's merged units.
- I4: invariance, dense/sparse parity and finite-difference contracts take a checkpoint's architecture via `APUF_CONTRACT_CKPT` (fallback: the historical small model).
- I5: `benchmarks/benchmark_apuf_invariant.py` gains `--hidden/--rank/--radial-channels/--cutoff/--max-z/--config-from-ckpt/--element/--json-out`; defaults unchanged.
- I6: `benchmarks/compare_three_models.py` forwards `--apuf-angular-species-rank` and `--apuf-cutoff`, records every subprocess argv and checkpoint digest in the run JSON, and runs sealed APUF-only screens without `--test`.

## v0.7.2 — stress-unit harmonization and three-framework protocol

- Added APUF `--stress-loss-unit GPa`; only the stress residual used in MSE is converted, while metrics remain in eV/A^3 and GPa.
- Added configurable APUF gradient clipping and TF32 control; comparison profile uses TF32 off and clip norm 1.
- Harmonized from-scratch comparison coefficients to E=1, F=1, S=0.1 with stress in GPa.
- Common comparison supervises all labelled stress structures per batch.
- MatterSim common comparison fits train-only elemental energy shift and disables optional force RMS scaling by default.
- CHGNet comparator now fits AtomRef on train-only structures and uses the same CoverageShuffle sample sequence as APUF/MatterSim.
- Added `benchmarks/compare_three_models.py` for sequential cross-environment APUF/MatterSim/CHGNet runs and unified test metrics.
- Added stress unit conversion and comparison protocol tests.
- Stage s14 freezes the v0.7.2 source and metric definitions, adds optional run provenance to trainer checkpoints, and adds an offline three-split reproduction command.
- Stage s16 audits digest-bound label declarations and split-manifest units. It reports per-field measurements, contradictions, and composition abstentions, and records the declaration and audit digests alongside the verdicts in prepared manifests.
- The label audit distinguishes declared force units and tensor conventions from independent measurements, reports unverifiable atom assignments, and separates EOS slope deviations from unit discrimination. Per-frame records are available with `--frames-out`. The float64 derivative contract now records the roundoff crossover down to h = 10⁻⁷ and checks torque on four seeds.
- Stage s17 adds dataset registry cards with provenance, label coverage and ranges, duplicate pair counts, and per-frame structural or trajectory groups. Cards now identify duplicate pairs, compare periodic supercells, and report block-period evidence and merged families for split checks.
- Stage s18 adds four audited split policies, train-only elemental and tensor statistics, base-run chronological cuts, and guarded OOD quarantine. The cross-size audit found 378 supercell duplicate crossings in the published v0.7.2 sequential benchmark, including 43 of 751 test frames duplicated in train.
- Stage s19 adds held-out energy, force and stress metrics, train-only baselines, and composition and structural error breakdowns.
- Grouped splits now stratify intact families by mean E/atom and cap each held-out family at 20%. Grouped, chronological and composition holdout record measured label distributions and energy guard outcomes, with `--report-only` for existing splits.


## Unreleased — v0.7.1 candidate (S1–S3 code; not yet accepted)

Version strings stay at 0.7.0 until the driver's measurements pass the s10 rev-2 acceptance gate.

- Stage s15 adds seeded periodic graph, descriptor invariance and cosine cutoff regularity tests, covering ASE/NumPy model parity, NumPy shift restoration across image cells, coincidence and clamp force scales, a precision-straddling pair, skin reuse across the cutoff, Richardson curvature and extxyz failure fixtures. The v0.7.1 builder tests also cover multi-cell offsets, per-frame edge multiplicities and fallback selection.
- `src/neighbors.py`: exact numpy periodic neighbour builder (`numpy_neighbor_arrays`). It wraps
  positions to fractional coordinates, searches `floor((cutoff+skin)/h_k)+1` images per periodic
  axis (`h_k` = plane spacing), restores shifts to the caller's (unwrapped) convention, and
  decides inclusion with ASE's own expression and strict `<`. `numpy_builder_plan` checks
  geometry before any allocation: non-periodic cells, missing/degenerate cell vectors and more
  than 2e6 candidates (`N^2` x images over periodic axes only) route to ASE.
- `train_apuf.py`: `--neighbor-builder {ase,numpy}` (default `ase`; numpy is opt-in until its
  gates pass). `--neighbor-skin` default 1e-3 A for training/evaluation (was 0.5). Training
  geometry is fixed, so edges beyond the cutoff contribute exactly zero; 1e-3 is a float32
  margin, not a proof. `precision_safe_skin` rebuilds any structure whose float32 distance error
  bound could use half the margin with skin >= 0.5. `CachedNeighborGraph` (MD/inference) keeps 0.5.
- Run log and summary: per-split edges/frames/degree, frames built by ASE, frames with an
  escalated skin; summary gains `neighbor_builder`, `neighbor_skin`, `lambda_energy`,
  `lambda_force`, `lambda_stress` and `neighbor_stats_per_split`. `tensor_cache_seconds` covers
  all three splits; `total_edges`/`mean_*` still describe train only.
- `training_sample_loss` holds the per-structure loss the training loop already used (same
  expression); `tools/diagnose_v071.py grad-parity` calls it, so its gradients are training gradients.
- `tools/diagnose_v071.py`: `profile-cache`, `graph-parity`, `eval-ckpt`, `grad-parity`.
  Model evaluation requires an explicit `--split`; test is read only when the driver names it.
  `--fixture straddle` provides a pair whose float64 distance is outside the cutoff but whose
  float32 recomputation is inside.
- `src/stress_convention.py`: prints `label_gate` = PASS / STOP / INCONCLUSIVE. STOP needs a
  recognized non-ASE convention with |correlation| >= 0.9; an unrecognized slope is INCONCLUSIVE.
  The exit code is unchanged.
- Decision rules kept apart (s10 gate amendments 1 and 4): test results never select a default;
  adopting a stress recipe and attributing its cause are separate verdicts. A win by the
  combined arm only allows adoption with the cause recorded as inconclusive.

Not changed: model maths, `state_dict` keys, checkpoint config, optimiser/scheduler, lambda
defaults, `--stress-per-batch`, sampler, split, `VERSION`, README heading, `proof/lakefile.lean`.
S5 (fused force/stress backward) is not implemented; it is conditional on the stress ablation.

Known, not fixed here: `train_apuf.py` enables TF32 matmuls on CUDA, and the model forms
`positions @ (I+eps)^T` and `shifts @ lattice` with `matmul`. If cuBLAS rounds these to TF32,
geometry on the GPU carries errors far larger than the 1e-3 A margin, which the float32 guard
does not model. The diagnostic records `matmul_identity_max_abs_error_A` on the device. The
dense backend's image shell (`ceil(cutoff/sigma_min)` on raw positions) assumes wrapped
coordinates.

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
