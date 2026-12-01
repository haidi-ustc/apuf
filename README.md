# APUF-Lite v0.6.9

A small, invariant machine-learned interatomic potential (MLIP) for a single-element PES,
with a Lean 4 theory layer and a reproducible benchmark/training harness.

- Python model: `src/apuf_invariant.py` — permutation/rotation/translation-invariant energy
  model with radial + angular invariants, per-atom scalar readout, `76k` trainable parameters
  by default.
- Lean 4 theory: `APUF/` (10 modules) + `APUF.lean`, built by Lake against mathlib v4.19.0.
- Training entry point: `train_apuf.py` (energy + forces + stress).
- Tests: 57 unittest cases in `tests/`, plus Lean typechecking of every module.

## Layout

```
APUF/               Lean 4 theory modules (Lake library `APUF`)
APUF.lean           theory root, imports all modules
lakefile.lean       Lake package definition (version must match VERSION)
lean-toolchain      Lean toolchain pin (leanprover/lean4:v4.19.0)
src/                model, data pipeline, stress convention, low-rank and LECER helpers
tests/              unit tests (model, data, stress, sampler, training)
benchmarks/         APUF-invariant, LECER and MatterSim-comparison benchmarks
train_apuf.py       training entry point
tools/              dataset preparation, MatterSim comparison, source patching helpers
scripts/            install / environment / Lean-cache / onekey (PowerShell) scripts
docs/               current design and measurement notes (see docs/README.md)
docs/archive/       superseded design notes, kept for provenance
lean-legacy/        pre-0.5 `APUFLite` Lean scratch files, not built by Lake
results/            generated outputs (see results/README.md); archive/ holds old runs
references/         MatterSim source snapshot used by the benchmark documentation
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
bash scripts/setup_lean_once.sh
bash scripts/setup_apuf_lean_cache.sh online   # once, with network
bash scripts/setup_apuf_lean_cache.sh          # offline afterwards
```

## Train

```bash
python -u train_apuf.py \
  --data data/Li.xyz --split-dir results/auto_split \
  --epochs 40 --max-steps-per-epoch 1500 \
  --batch-size 8 --stress-per-batch 1 \
  --lr 5e-4 --device cuda --seed 42 \
  --out results/apuf_v069.pt
```

`radial_scalars` is on by default (v0.6.7+); `--no-radial-scalars` reproduces the v0.6.5
model. `--max-steps-per-epoch 0` visits every training structure in each epoch.

## Measure

```bash
bash onekey_test.sh                                    # full acceptance run (writes results/)
python benchmarks/benchmark_apuf_invariant.py --help    # phase costs, atoms/s
python -m src.stress_convention data/Li.xyz             # dataset sign/units audit
python tools/compare_mattersim.py --help                # pretrained MatterSim baseline
python benchmarks/compare_mattersim_scratch.py --help   # size-matched scratch comparison
```

## Measured accuracy

Li dataset (32-atom frames), sequential split 6008/751/750, seed 42, test split MAE.
Full protocol and per-run notes: `docs/MODEL_COMPARISON.md`.

| model | params | structures seen | E (eV/atom) | F (eV/Å) | S (eV/Å³) |
|---|---|---|---|---|---|
| APUF-Lite v0.6.8 | 75,661 | 60,000 | 0.01046 | 0.01707 | 0.003645 |
| APUF-Lite v0.6.8 | 75,661 | 10,000 | 0.0282 (valid) | 0.0306 | 0.0069 |
| MatterSim M3Gnet, from scratch | 75,593 | 60,000 | 0.00592 | 0.01648 | 0.000452 |
| MatterSim M3Gnet, from scratch | 75,593 | 10,000 | 0.01160 | 0.02560 | 0.000780 |
| constant predictor | — | — | 0.2299 | — | — |

The v0.6.5 model without radial scalars reached 0.1067 eV/atom at the same 10k budget, and
0.090 eV/atom training RMSE was the ceiling on a 256-frame overfit probe — the capacity
argument behind `--radial-scalars` is in `docs/CAPACITY_V066.md`.

## Versioning

`VERSION`, the first line of this README and `lakefile.lean` must agree. Change history is in
`CHANGELOG.md`; per-version measurement notes live in `docs/`.
