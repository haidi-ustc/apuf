# APUF-Lite v0.7.2

A small, invariant machine-learned interatomic potential (MLIP) for a single-element PES,
with a Lean 4 theory layer and a reproducible benchmark/training harness.

- Python model: `src/apuf_invariant.py` — permutation/rotation/translation-invariant energy model with species-conditioned radial shells, first/second-order angular invariants, and sparse periodic edges, `80.6k` trainable parameters
  by default.
- Lean 4 theory: `proof/` — 11 modules under `proof/APUF/` plus `proof/APUF.lean`, built by
  Lake against mathlib v4.19.0.
- Training entry point: `train_apuf.py` (energy + forces + stress).
- Tests: 67 unittest cases in `tests/`; Lean typechecking is run by OneKey when the isolated cache is available.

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
  --batch-size 8 --stress-per-batch 1 \
  --neighbor-backend sparse --neighbor-skin 0.5 \
  --lr 5e-4 --device cuda --seed 42 \
  --out results/apuf_v070.pt
```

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

Li dataset (32-atom frames), sequential split 6008/751/750, seed 42, test split MAE.
Full protocol and per-run notes: `docs/MODEL_COMPARISON.md`.

| model | params | structures seen | E (eV/atom) | F (eV/Å) | S (eV/Å³) | train wall |
|---|---|---|---|---|---|---|
| APUF-Lite v0.6.8 | 75,661 | 60,000 | 0.01046 | 0.01707 | 0.003645 | ~1,400 s (35 s/epoch) |
| APUF-Lite v0.6.8 | 75,661 | 10,000 | 0.0282 (valid) | 0.0306 | 0.0069 | ~540 s |
| MatterSim M3Gnet, from scratch | 75,593 | 60,000 | 0.00592 | 0.01648 | 0.000452 | 1,055 s |
| MatterSim M3Gnet, from scratch | 75,593 | 10,000 | 0.01160 | 0.02560 | 0.000780 | 195 s |
| CHGNet, from scratch | 72,733 | 60,000 | 0.08210 | 0.04788 | 0.000893 | 3,152 s |
| CHGNet, from scratch | 72,733 | 10,000 | 0.17085 | 0.09682 | 0.001187 | 545 s |
| constant predictor | — | — | 0.2299 | — | — | — |

Wall time is the training loop on one RTX 4090 D, batch 8, including per-epoch validation.
The 6.97 ms / 32-atom inference figure is a v0.6.8 dense-path historical measurement, not a v0.7.0 sparse-path result.

The v0.7.0 architecture has not yet been DFT-retrained or measured for accuracy; do not reuse the historical v0.6.8 numbers as v0.7.0 results. The v0.6.5 model without radial scalars reached 0.1067 eV/atom at the same 10k budget, and
0.090 eV/atom training RMSE was the ceiling on a 256-frame overfit probe — the capacity
argument behind `--radial-scalars` is in `docs/CAPACITY_V066.md`.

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
