# APUF-Lite v0.7.2

A small, invariant machine-learned interatomic potential (MLIP) for a single-element PES,
with a Lean 4 theory layer and a reproducible benchmark/training harness.

- Python model: `src/apuf_invariant.py` — permutation/rotation/translation-invariant energy model with species-conditioned radial shells, first/second-order angular invariants, and sparse periodic edges, `98.2k` trainable parameters
  in the current configuration (`80.6k` at the v0.7.2 default architecture).
- Lean 4 theory: `proof/` — 11 modules under `proof/APUF/` plus `proof/APUF.lean`, built by
  Lake against mathlib v4.19.0.
- Training entry point: `train_apuf.py` (energy + forces + stress).
- Tests: 320 unittest cases in `tests/`; Lean typechecking is run by OneKey when the isolated cache is available.

## Layout

```
proof/              Lean 4 layer (self-contained Lake package)
proof/APUF/         theory modules (Lake library `APUF`)
proof/APUF.lean     theory root, imports all modules
proof/lakefile.lean package definition (version must match VERSION)
proof/lean-toolchain pinned toolchain (leanprover/lean4:v4.19.0)
proof/setup_*.sh    elan bootstrap and the isolated mathlib cache helpers
src/                model, data pipeline, stress convention, low-rank and LECER helpers
tests/              unit tests (model, data, stress, sampler, training)
benchmarks/         APUF-invariant, LECER and MatterSim-comparison benchmarks
train_apuf.py       training entry point
tools/              dataset preparation, MatterSim comparison, source patching helpers
scripts/            install / benchmark-environment / PowerShell acceptance scripts
docs/               design notes, measurements and the v0.6.9 test report
results/            generated outputs (see results/README.md)
examples/           small sample dataset (Li.xyz, 63 frames)
onekey_test.sh      PES acceptance script: tests + Lean + benchmarks + feedback zip
```

## Install

```bash
# project-local virtualenv (the PES layout expects it at the pes root)
bash scripts/install_apuf.sh            # or: bash scripts/install_apuf.sh cuda
source ../.venv/bin/activate
```

Lean needs elan and a warm mathlib cache:

```bash
bash proof/setup_lean_once.sh                    # elan + pinned toolchain
bash proof/setup_apuf_lean_cache.sh online       # once, with network
bash proof/setup_apuf_lean_cache.sh              # offline afterwards
cd proof && lake build                            # typecheck the theory
```

## Train

```bash
python -u train_apuf.py \
  --data data/Li.xyz --split-dir results/auto_split \
  --epochs 40 --max-steps-per-epoch 1500 \
  --batch-size 8 --stress-per-batch 8 \
  --neighbor-backend sparse --neighbor-skin 0.5 \
  --radial-channels 12 --lambda-stress 8e-4 \
  --batch-frames --volume-guard hostside \
  --lr 5e-4 --device cuda --seed 42 \
  --out results/apuf_current.pt
```

`--radial-channels 12` and `--lambda-stress 8e-4` are the current accuracy configuration (see
"Measured accuracy"); drop them for the v0.7.2 default architecture. `--batch-frames` and
`--volume-guard hostside` are the speed configuration; both default off and neither changes output.

`radial_scalars` is on by default (v0.6.7+); `--no-radial-scalars` reproduces the pre-v0.6.7 radial path. v0.7 adds `radial_species`, `angular_quadrupole` and low-rank `angular_species_rank`; old checkpoints default these flags off. `--max-steps-per-epoch 0` visits every training structure in each epoch.

## Measure

```bash
bash onekey_test.sh                                    # full acceptance run (writes results/)
python benchmarks/benchmark_apuf_invariant.py --help    # phase costs, atoms/s
python -m src.stress_convention data/Li.xyz             # dataset sign/units audit
python tools/compare_mattersim.py --help                # pretrained MatterSim baseline (cached sparse neighbor list)
python benchmarks/compare_mattersim_scratch.py --help   # size-matched scratch comparison
```

## Measured accuracy

Li dataset, grouped structure holdout (train 6 007 / valid 751 / test 751 frames), three seeds each,
sealed test split, evaluated with `tools/diagnose_v071.py eval-ckpt` on the saved checkpoint.
Full protocol and per-run notes: `docs/MODEL_COMPARISON.md`; stage write-up: `PLAN.md` §20.

Current configuration — `--radial-channels 12 --lambda-stress 8e-4` (GPa), everything else at the v0.7.2
default (rank 8, hidden 64, cutoff 5.0 Å, decay 2.0, sparse backend, skin 0.5):

| model | params | E (eV/atom) | F (eV/Å) | S (eV/Å³) | S (GPa) | train wall |
|---|---|---|---|---|---|---|
| **APUF-Lite, current** | 98,161 | **0.005422** | **0.012286** | **0.000653** | 0.105 | 843 s |
| MatterSim M3Gnet, from scratch | 75,593 | 0.010360 | 0.018523 | 0.000717 | 0.115 | 1,385 s |
| CHGNet, from scratch (1 seed) | 72,733 | 0.085240 | 0.097179 | 0.002257 | 0.362 | 2,650 s |

Seed-to-seed standard deviation for the current run: E 0.000689, F 0.000112, S 0.000020.
Normalised against the frozen denominators used by the comparison harness
(0.10283 eV/atom, 0.14221 eV/Å, 0.014811 eV/Å³), these are **energy 5.27 %, force 8.64 %, stress 4.41 %**
against MatterSim's 10.08 / 13.02 / 4.84 — APUF is ahead on all three at a matched training budget.

Wall time is one RTX 4090 D, batch 8, 40 epochs × 1 500 frames including per-epoch validation, with the
persistent tensor cache warm and the batched frame path enabled.

### What made the difference

Two archived knobs, and they only work together:

- `--lambda-stress` in **GPa** entered the squared loss 160.2² ≈ 25 700 × larger than the same residual in
  eV/Å³, so the stress term carried 98 % of the gradient norm while force carried 0.6 %. At the v0.7.2 value
  of 0.1 GPa the force error was 21.7 %; at 2e-4 it is 13.3 % and at 8e-4 it is 8.6 %.
- `--radial-channels 12` supplies the short-range radial detail the stress and force derivatives need.
  At radial 4 the weight alone stalls at 6.9 % stress; at `lambda-stress 2e-4` the resolution alone stalls
  at 5.3 %. Together they reach 4.41 %.

Ruled out by measurement (each with a recorded result): descriptor width, envelope decay, low-rank `rank`,
an explicit volume basis in the energy, and constant or volume-linear pressure corrections. See `PLAN.md` §20.

**Portability warning.** `--lambda-stress` is expressed in GPa at the flag but the internal residual is
eV/Å³. Any dataset with a different stress magnitude needs the weight re-expressed in eV/Å³ before training,
or the gradient imbalance returns silently.

### Training speed

| change | effect |
|---|---|
| `--batch-frames` (opt-in, off by default) | training step 23.0 → 177.8 structures/s (7.5 ×) |
| full 40-epoch protocol, end to end | 3 063 s → 843 s (3.6 ×) |
| persistent tensor cache | 450 s → 5 s per run after the first |
| `--volume-guard hostside` | 8.05 → 0.05 device syncs per update (~8 % of epoch time) |

The batched path reproduces the looped model exactly — identical test metrics at protocol scale, and a
float64 replay gate that agrees to 1e-11 on gradients, parameters and Adam moments (`tools/replay_batched.py`).
It stays opt-in so v0.7.2 default behaviour remains bit-reproducible. The per-frame evaluation loop is still
unbatched and now accounts for ~65 % of epoch time.

## Versioning

`VERSION`, the first line of this README and `lakefile.lean` must agree. Change history is in
`CHANGELOG.md`; per-version measurement notes live in `docs/`.

See `docs/GEOMETRY_AND_SPARSE_V070.md` for the radial/angle derivation, sparse edge semantics, checkpoint compatibility and dense/sparse ablations.

## v0.7.2: stress-unit harmonization and three-model comparison

The APUF trainer now defaults to the common stress-unit profile: E=1, F=1,
S=0.1 with stress MSE in GPa. It converts the stress residual to GPa only for
the optimization loss; reported stress MAE remains available in eV/A^3 and
GPa. By default every labelled structure in a batch contributes stress loss.
Use `--stress-per-batch 1` only when intentionally reproducing sparse stress
supervision.

Run all three from scratch on the same split and budget:

```bash
python benchmarks/compare_three_models.py \\
  --train results/split/train.extxyz \\
  --valid results/split/valid.extxyz \\
  --test results/split/test.extxyz \\
  --epochs 10 --max-steps-per-epoch 1000 --batch-size 8 --seed 42 \\
  --device cuda \\
  --python-apuf ../.venv/bin/python \\
  --python-mattersim ../.venv-apuf-bench/bin/python \\
  --python-chgnet ../.venv-apuf-bench/bin/python \\
  --out-dir results/three_model_common_v072
```

See `docs/THREE_MODEL_FAIR_COMPARISON_V072.md` for the exact loss conversion,
train-only energy references, sampling parity and comparison limitations.
