# APUF-Lite v0.6.9 — test and measurement report

Every number here comes from a run on this machine; nothing is extrapolated. Where a number is
single-seed or outside a model's usual regime, it says so.

## 1. Environment

| item | value |
|---|---|
| Python | 3.9.20 (project target; the v0.6.5 release was silently 3.10-only until fixed) |
| torch | 2.2.0+cu121, CUDA available, RTX 4090 D (24 GB) |
| numpy / ASE | 1.26.4 / 3.25.0 |
| Lean | leanprover/lean4 v4.19.0, mathlib v4.19.0 from the isolated cache |
| MatterSim | 1.1.0 (benchmark environment) |
| CHGNet | 0.3.8 (same environment as MatterSim) |

## 2. Acceptance run (`onekey_test.sh`)

```
PY=PASS TRAIN_CLI=PASS LEAN=PASS DATA_SPLIT=PASS
Lean cache: CENTRAL_CACHE_READY      no-sorry scan: PASS
feedback zip: results/APUF-Lite-v0.6.9-feedback.zip (211,627 bytes)
```

- Python suite: 57 tests, all passing (`results/python_test.log`), run on Python 3.9.20.
- Training CLI: `train_apuf.py --help` exits 0 and the default model reports 75,661 parameters.
- Lean: 11 files (10 `APUF/` modules + `APUF.lean`) typecheck; no `sorry`/`admit`.
- Dataset smoke: `examples/Li.xyz` split into train/valid/test with a manifest; the truncated
  trailing frame (3/32 atom rows) is detected and excluded, not silently truncated.
- Benchmarks: APUF-invariant and legacy LECER smoke both exit 0.

Two defects were found by this run and fixed:

1. `statistics.correlation` (Python 3.10+) crashed the stress-convention test on 3.9.
2. A double-backward error in the folded-angular test made it pass only by accident.

A third was found during the v0.6.9 reorganisation: `onekey_test.sh` in the delivered tree ended
inside an unterminated heredoc, so it never wrote the feedback zip. The writer is restored and
now skips (and reports) artifacts a given run did not produce.

## 3. Training — Li, 40 epochs

Command (v0.6.8 defaults, radial scalars on, batch 8, 1,500 structures/epoch, 188 updates/epoch):

```
train_apuf.py --data data/Li.xyz --split-dir <split> \
  --epochs 40 --max-steps-per-epoch 1500 --batch-size 8 --stress-per-batch 1 \
  --lr 5e-4 --device cuda --seed 42
```

| epoch | E MAE (eV/atom) | F MAE (eV/Å) | S MAE (eV/Å³) |
|---|---|---|---|
| 1 | 0.0975 | 0.0597 | 0.0154 |
| 5 | 0.0416 | 0.0384 | 0.0076 |
| 10 | 0.0169 | 0.0227 | 0.0038 |
| 20 | 0.0139 | 0.0167 | 0.0037 |
| 30 | 0.0117 | 0.0165 | 0.0036 |
| 40 | 0.0183 | 0.0163 | 0.0034 |

Best-validation checkpoint, **test split**: E 0.01046 eV/atom, F 0.01707 eV/Å,
S 0.003645 eV/Å³. Wall time ≈ 35 s/epoch, 1,400 s total. Constant predictor: 0.2299 eV/atom,
so the model is about 22× better than a constant, and about 1.8× behind a size-matched M3GNet at
the same budget (§5).

## 4. Why the model looks like this (ablation, 10k structures each)

| run | config | updates | E | F | S |
|---|---|---|---|---|---|
| reference | λE/λF default, batch 32 | 329 | 0.116 | 0.060 | 0.022 |
| E1 | λE=10, λF=1 | 320 | 0.1103 | 0.0834 | 0.0201 |
| E2 | 256-frame overfit, batch 8 | 800 | — | — | — |
| E3 | batch 8, 10×1000 | 1250 | 0.1067 | 0.0527 | 0.0209 |
| E4 | random split instead of sequential | 320 | 0.1234 | 0.0623 | 0.0217 |

E2 is the decisive one: on only 256 frames the training energy RMSE stalls at **0.090 eV/atom**
and never reaches the 0.05 target, so the old model could not represent the data even without
generalisation pressure. E1 shows loss weighting is not the bottleneck, E4 shows the sequential
holdout is not out of distribution. That evidence is what justified `--radial-scalars`
(validation energy 0.1067 → 0.0282 eV/atom at identical budget; test 0.11563 → 0.02374,
`docs/CAPACITY_V066.md`).

## 5. Three-way comparison, all trained from scratch

Same split, seed 42, batch 8; "structures" is the number of frames presented to the optimiser.

| model | params | structures | E (eV/atom) | F (eV/Å) | S (eV/Å³) | wall |
|---|---|---|---|---|---|---|
| MatterSim M3Gnet | 75,593 | 10,000 | 0.01160 | 0.02560 | 0.000777 | 195 s |
| MatterSim M3Gnet | 75,593 | 60,000 | 0.00592 | 0.01648 | 0.000452 | 1,055 s |
| APUF-Lite v0.6.8 | 75,661 | 10,000 | 0.02374 | 0.03334 | 0.00748 | 260 s |
| APUF-Lite v0.6.8 | 75,661 | 60,000 | 0.01046 | 0.01707 | 0.003645 | 1,425 s |
| CHGNet (dim 40, 2 conv) | 72,733 | 10,000 | 0.17085 | 0.09682 | 0.001187 | 545 s |
| CHGNet (dim 40, 2 conv) | 72,733 | 60,000 | 0.08210 | 0.04788 | 0.000893 | 3,152 s |
| APUF v0.6.5, no radial scalars | 75,405 | 10,000 | 0.11563 | 0.05491 | 0.02161 | 249 s |
| constant predictor | — | — | 0.2299 | — | — | — |

Reading: at equal parameters and equal data, MatterSim's M3GNet is the strongest of the three —
~1.8× better on energy and ~8× on stress at 60k, with forces essentially tied with APUF. CHGNet
is worst on energy and force at both budgets (0.171 → 0.082 eV/atom between 10k and 60k) but has
the second-best stress error and is the slowest per structure (3,152 s for 60k). At 10k its
energy error is only 25% better than a constant predictor; the comparison is outside its normal
training regime either way. APUF's case is not the last 0.005 eV/atom: it is 76k parameters in one Python file,
with a Lean-checked invariant/scaling theory and a 57-test suite.

## 6. Physical sanity check (bcc Li)

- Model: a₀ = 3.4718 Å, B₀ ≈ 14.8 GPa from an equation-of-state scan of the converged checkpoint.
- Labelled data: the minimum-energy volume corresponds to a₀ = 3.3789 Å (+2.75% model error).
- The label-side curvature fit (B₀ ≈ 51 GPa on a ±4 Å³/atom window) is **not** a trustworthy
  reference: the dataset's minimum-volume frame is 8.4 Å³/atom, i.e. it is a strained mixed
  ensemble rather than a clean E–V series. The model's B₀ agrees with bcc Li literature
  (~12–14 GPa), which is reassuring but not a substitute for a proper EOS reference.

## 7. Known limitations

- One element (Li), 32-atom frames, no DFT holdout, no NPT/NVT stability run, no defect or
  surface test. Accuracy statements apply to this dataset only.
- Single seed per configuration; differences below ~10% between rows are not resolvable.
- CHGNet and MatterSim rows use their own training loops; only the data, parameter count,
  batch size and structure budget are matched, not the recipe.
- The 10k APUF row reports validation (the 10k runs were ablations); every other row is test.
- Artifacts from v0.6.4 and earlier were moved out of the project to
  `old/APUF-Lite-legacy-0.6.9/results-archive/`; they include logs produced by other machines and
  are history, not evidence for this version.

## 8. Reproduce

```bash
bash onekey_test.sh                                  # acceptance; APUF_PYTHON=<python> to override
python -m src.stress_convention data/Li.xyz          # label sign/units audit
python benchmarks/compare_mattersim_scratch.py --help
python benchmarks/compare_chgnet_scratch.py --help
```
