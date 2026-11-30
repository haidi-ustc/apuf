# APUF-Lite v0.6.8

## OneKey

```bash
cd ~/dev/pes/APUF-Lite-v0.6.4
bash onekey_test.sh
```

## Recommended training command

```bash
source ~/dev/pes/.venv/bin/activate
cd ~/dev/pes/APUF-Lite-v0.6.4

python -u train_apuf.py \
  --data examples/Li.xyz \
  --split-dir data/auto_split \
  --epochs 40 \
  --max-steps-per-epoch 1500 \
  --batch-size 32 \
  --stress-per-batch 1 \
  --lr 5e-4 \
  --device cuda \
  --seed 42 \
  --out results/apuf_v064.pt \
  2>&1 | tee results/training_v064.log
```

### Changes in v0.6.8

- `benchmarks/compare_mattersim_scratch.py`: a size-matched M3Gnet
  (75,593 parameters, no pretrained weights) trained from scratch with
  MatterSim's own training loop. It uses the same split files and the same
  structure budget as APUF (default 10 epochs x 1000 structures, batch 8).
  It reports test E/F/S MAE, parameters, wall time and the constant-predictor
  baseline. The script exits with status 3 if `mattersim` is not installed.
  See `docs/MATTERSIM_COMPARISON.md` for the protocol and commands.
- `train_apuf.py` records the trainable parameter count in
  `training_timing.json`.

### Changes in v0.6.7

- `radial_scalars` is now **on by default** (constructor and `train_apuf.py`).
  Use `--no-radial-scalars` to reproduce the v0.6.5 model exactly. Every
  checkpoint records the mode (`config["radial_scalars"]`) and `code_version`.
  Load checkpoints with `model_from_config` so pre-v0.6.6 checkpoints
  rebuild flag-off.
- Measured on Li. Same split, seed 42, same budget: 10 epochs x 1000
  structures, batch 8, default loss weights. Constant-predictor baseline:
  0.224 eV/atom on validation.

  | radial_scalars | E MAE eV/atom (/ baseline) | F MAE eV/A | S MAE eV/A^3 |
  |---|---|---|---|
  | off, epoch-7 reference of a batch-32 run | 0.116 (0.52) | 0.060 | 0.022 |
  | off (run E3, matched control) | 0.1067 (0.48) | 0.0527 | 0.0209 |
  | **on** | **0.0282 (0.13)** | **0.0306** | **0.0069** |

  Single seed, still improving at epoch 10. Full table in
  `docs/CAPACITY_V066.md`.
- The benchmark builds the default (flag-on) model; use
  `--no-radial-scalars` to reproduce pre-v0.6.7 benchmark numbers.

### Changes in v0.6.6

- New opt-in flag `--radial-scalars`: adds K per-atom Gaussian-shell
  radial densities to the radial readout. It targets the measured capacity
  plateau on single-element Li. Default off; with the flag off, results are
  identical to v0.6.5. See `docs/CAPACITY_V066.md`.
- Report energy MAE next to the constant-predictor baseline
  (Li validation: 0.224 eV/atom).
- `train_apuf.py` prints a `[MODEL]` line with the parameter count and the flag.

### Changes in v0.6.5

- Stress convention made explicit and tested: model stress is
  `(1/V) dE/d eps` in eV/A^3, tensile positive, the same as ASE/extxyz labels
  (see `docs/FORCE_STRESS_TRAINING.md`, `tests/test_stress_convention.py`).
  Check a dataset with `python -m src.stress_convention DATA.extxyz`.
- `benchmarks/benchmark_apuf_invariant.py` adds a per-phase breakdown
  (inference vs `create_graph` training, with/without stress, optimizer) and a
  per-update cost model; the legacy summary lines are unchanged.
- Angular branch folds `1/|r|` into the pair weight (same function, fewer
  pair-sized intermediates). See `docs/PROFILING_V065.md`.
- Version strings aligned: `VERSION`, this README and `lakefile.lean`.

### Main changes (v0.6.4)

- Deterministic shuffled-cycle sampling without replacement until all train
  structures have been visited.
- Effective batch default 32 (gradient accumulation), giving about 47
  optimizer updates per 1500-structure epoch.
- One stress-labelled structure per optimizer batch by default.
- AdamW + ReduceLROnPlateau; normalized multi-task validation score selects
  one best checkpoint.
- Tensor/label caching and precomputed periodic image shifts.
- Device, CUDA build, GPU name, peak allocated/reserved memory, epoch time,
  validation time and throughput in logs.

For full data coverage in every epoch use `--max-steps-per-epoch 0`.
For stronger stress supervision use `--stress-per-batch 2`.
This version still processes structures sequentially; it is not true
vectorized multi-structure GPU batching.
