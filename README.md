# APUF-Lite v0.6.6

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
