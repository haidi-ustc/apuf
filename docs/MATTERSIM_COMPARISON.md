# APUF vs MatterSim (M3Gnet), both trained from scratch

Script: `benchmarks/compare_mattersim_scratch.py` (added in v0.6.8).

## Protocol

- **No pretrained weights.** M3Gnet is freshly initialised from MatterSim's own model class. No
  MatterSim checkpoint is downloaded or loaded. The upstream source archive is not bundled with
  this release; the benchmark runs against the installed `mattersim` package (1.1.0), and
  `scripts/setup_apuf_benchmark_env.sh` explains how to supply the source if you need it.
- **Same data.** Both models read the same `train.extxyz`, `valid.extxyz` and
  `test.extxyz` files (the split produced by `train_apuf.py --data ...`
  / `tools/prepare_dataset.py`). Labels: total energy (eV), forces (eV/A), stress
  (eV/A^3, ASE sign). The MatterSim script fails loudly on any frame without
  all three labels.
- **Same structure budget.** The default is 10 epochs x 1000 structures with
  batch size 8, which gives 10,000 structure visits and 1250 optimizer
  updates for each model. The MatterSim run picks its per-epoch structures
  with APUF's own `CoverageShuffle` and the same seed, so both models see the
  same structures in the same order.
- **Size-matched by total parameter count.** M3Gnet uses blocks=3, units=36,
  max_l=3, max_n=3, cutoff 5.0 A and a three-body cutoff of 4.0 A, giving
  75,593 trainable parameters. The APUF default (v0.6.7+, radial_scalars on)
  has 75,661. Caveat: on single-element Li, most of APUF's parameters sit in
  per-element tables. Only about 6.2k of them (the Z=3 rows plus the readouts)
  affect Li predictions. For M3Gnet that figure is about 72k (all but 94
  unused embedding columns). Totals match; effective capacity on Li does not.
- **Each model uses its own training recipe.** Neither recipe was tuned for
  this comparison.

| | APUF (`train_apuf.py` defaults) | M3Gnet (MatterSim `Potential.train_model`) |
|---|---|---|
| optimizer | AdamW lr 5e-4, ReduceLROnPlateau | Adam lr 1e-3 (eps 1e-7), StepLR(10, 0.95) per epoch |
| update | gradient accumulation over 8 structures | one batched step over 8 structures |
| loss | MSE: 1*E/atom + 10*F + 1*S (eV/A^3) | MSE: E/atom + 1.0*F + 0.1*S (GPa) |
| stress supervision | 1 structure per batch | every structure |
| grad clip | 10 | 1.0 |
| weight averaging | none | EMA 0.99 (validation/test use EMA weights) |
| energy reference | least-squares per-element reference, fitted on train | `AtomScaling`: per-species linear-regression shift and per-species force-RMS scale, fitted on train |
| model selection | best validation score | lowest MatterSim validation loss |

- **Same metrics.** Both models are tested on the test split. The metrics are
  energy MAE in eV/atom (per structure |dE|/N, averaged over structures),
  force MAE in eV/A (all components) and stress MAE in eV/A^3 (all 9
  components; MatterSim's GPa output is converted back). The constant
  predictor, which predicts the training-mean energy per atom for every test
  frame, is reported next to every energy MAE. Wall time is the training
  loop including per-epoch validation; data loading and graph conversion are
  reported separately.

## Commands

```bash
# APUF reference (same split files, same budget)
python -u train_apuf.py --train <split>/train.extxyz --valid <split>/valid.extxyz \
  --test <split>/test.extxyz --epochs 10 --max-steps-per-epoch 1000 --batch-size 8 \
  --device cuda --seed 42 --out results/cmp_apuf/apuf.pt

# M3Gnet from scratch, printed side by side with the APUF summary
python -u benchmarks/compare_mattersim_scratch.py --train <split>/train.extxyz \
  --valid <split>/valid.extxyz --test <split>/test.extxyz --epochs 10 --max-steps 1000 \
  --batch-size 8 --seed 42 --device cuda --out results/cmp_mattersim/mattersim_scratch.json \
  --apuf-summary results/cmp_apuf/training_timing.json
```

The MatterSim script exits with status 3 and does nothing if `mattersim`,
`torch`, `torch_geometric` or `ase` cannot be imported.

## Results

Measured on the Li dataset (7,509 frames, 32 atoms), sequential split 6,008/751/750, seed 42,
batch 8, one RTX 4090 D. Test-split MAE; the constant predictor is the training-mean energy.

| budget | model | parameters | train wall s | E MAE eV/atom | E / constant | F MAE eV/Å | S MAE eV/Å³ |
|---|---|---|---|---|---|---|---|
| 10,000 structures | APUF-Lite v0.6.8 | 75,661 | 260 | 0.02374 | 0.103 | 0.03334 | 0.00748 |
| 10,000 structures | M3Gnet (scratch) | 75,593 | 195 | 0.01160 | 0.050 | 0.02560 | 0.000777 |
| 10,000 structures | constant predictor | — | — | 0.2299 | 1.000 | — | — |
| 60,000 structures | APUF-Lite v0.6.8 | 75,661 | 1,425 | 0.01046 | 0.045 | 0.01707 | 0.003645 |
| 60,000 structures | M3Gnet (scratch) | 75,593 | 1,055 | 0.00592 | 0.026 | 0.01648 | 0.000452 |
| 60,000 structures | constant predictor | — | — | 0.2299 | 1.000 | — | — |

Every cell is test-split MAE on the same 750 frames. Both models improve by roughly 2x on
energy between the 10k and 60k budgets, i.e. neither has saturated. The 10k APUF and 10k M3Gnet
runs are short budget ablations (10 epochs of 1,000 structures); their validation energies were
0.0282 and 0.01036 eV/atom respectively, and the 60k APUF row is the 40-epoch run reported in
`TEST_REPORT_V069.md`.

The parameter-match caveat above still applies: the totals are within 0.1% of each other, but
on a single element part of APUF's table is unused, so "equal capacity" is a statement about
the number of weights, not about effective expressivity. That asymmetry is one plausible reason
the M3Gnet reaches a lower energy error at the same budget.
