# Three-way model comparison (Li, from scratch)

All numbers below were produced on the same data, split, seed and structure budget, with each
model trained from random initialisation (no pretrained weights) on one RTX 4090 D.

## Protocol

- Data: 7,509 frames of 32-atom Li, energies (eV), forces (eV/Å) and stress (eV/Å³, ASE /
  tensile-positive convention). Split sequentially 6,008 / 751 / 750 (train/valid/test), so the
  test block is a contiguous later slice of the trajectory, not a random sample.
- "Structures seen" = number of frames presented to the optimiser; both short runs see 10,000
  frames (1,250 updates at batch 8), both long runs see 60,000 frames (7,500 updates).
- Reported errors are **test-split MAE** throughout; validation numbers are only quoted where
  stated explicitly (10k budget: 0.0282/0.0306/0.0069 for v0.6.8, 0.1067/0.0527/0.0209 for
  v0.6.5). Stress is converted to
  eV/Å³ everywhere (MatterSim and CHGNet optimise it in GPa internally).
- Every energy number must be read against the constant predictor: **0.2299 eV/atom** on test.

## Results

| model | params | structures | E (eV/atom) | F (eV/Å) | S (eV/Å³) | wall |
|---|---|---|---|---|---|---|
| MatterSim M3Gnet, scratch | 75,593 | 10,000 | 0.01160 | 0.02560 | 0.000777 | 195 s |
| MatterSim M3Gnet, scratch | 75,593 | 60,000 | 0.00592 | 0.01648 | 0.000452 | 1,055 s |
| APUF-Lite v0.6.8 | 75,661 | 10,000 | 0.02374 | 0.03334 | 0.00748 | 260 s |
| APUF-Lite v0.6.8 | 75,661 | 60,000 | 0.01046 | 0.01707 | 0.003645 | 1,425 s |
| CHGNet (dim 40, 2 conv) | 72,733 | 10,000 | 0.17085 | 0.09682 | 0.001187 | 545 s |
| CHGNet (dim 40, 2 conv) | 72,733 | 60,000 | 0.08210 | 0.04788 | 0.000893 | 3,152 s |
| APUF v0.6.5, no radial scalars | 75,405 | 10,000 | 0.11563 | 0.05491 | 0.02161 | 249 s |
| constant predictor | — | — | 0.2299 | — | — | — |

## Configurations

APUF-Lite (this repository):

```
python train_apuf.py --data data/Li.xyz --split-dir <split> \
  --epochs 40 --max-steps-per-epoch 1500 --batch-size 8 --stress-per-batch 1 \
  --lr 5e-4 --device cuda --seed 42
```

MatterSim (size-matched, `benchmarks/compare_mattersim_scratch.py`): `M3Gnet(num_blocks=3,
units=36, max_l=3, max_n=3)`, wrapped in MatterSim's `Potential` with its own `train_model`
(normalised energies, StepLR, lr 1e-3, force/stress ratios 1.0/0.1), batch 8.

CHGNet (`benchmarks/compare_chgnet_scratch.py`): `atom_fea_dim=bond_fea_dim=angle_fea_dim=40,
n_conv=2` (72,733 params — CHGNet cannot go much smaller), zero-initialised `AtomRef` fitted on
the training split only, CHGNet's `Trainer` with Adam + CosLR, lr 5e-4, MSE on e/f/s with
stress weight 0.1.

## How to read this

- At 10k structures MatterSim leads on energy and force, APUF is second, CHGNet is last and
  barely beats a constant predictor on energy.
- At 60k structures MatterSim keeps a ~1.8x edge on energy and ~8x on stress; forces are a tie
  with APUF (0.0165 vs 0.0171). CHGNet closes part of its 10k gap (0.171 → 0.082 eV/atom) and
  ends up ~2x behind APUF on energy, ~3x on force, and 4x better than APUF on stress.
- CHGNet is judged far outside its design regime at both budgets (its published recipe is tens
  of epochs over MPtrj, roughly 10^6 structures), and it is also the slowest per structure seen
  (3,152 s for 60k). Its stress accuracy is competitive from the first 1,000 updates, which is
  the one axis where its bond/angle graph machinery pays off immediately.
- APUF-Lite's selling point is not the last 0.005 eV/atom; it is a 76k-parameter, single-file
  invariant model with a Lean-checked theory layer, a 57-test suite and a 1.4 s/epoch-per-1000
  structures training loop.

Raw evidence for every row is committed under `docs/measurements/`:

| file | run |
|---|---|
| `apuf_v068_10k.json` | APUF-Lite v0.6.8, 10 epochs x 1,000 structures (default weights) |
| `apuf_v068_40ep.json` | APUF-Lite v0.6.8, 40 epochs x 1,500 structures |
| `mattersim_scratch_10k.json`, `mattersim_scratch_60k.json` | size-matched M3Gnet, both budgets |
| `chgnet_scratch_10k.json`, `chgnet_scratch_60k.json` | size-matched CHGNet, both budgets |

The v0.6.5 no-scalars row has no JSON of its own: its figures come from the run log
`driver/results/s04_ablation/e3_b8.log` (10 epochs x 1,000 structures, radial scalars off).


## v0.7.0 status

The rows above are historical v0.6.8 / size-matched baselines. They are not
v0.7.0 measurements. v0.7.0 changes radial and angular features and adds a
sparse edge backend; it must be retrained and benchmarked on the same split,
seed, hardware and structure budget before any accuracy or GPU-speed claim is
made. `benchmarks/benchmark_apuf_invariant.py --backend both` compares dense
and sparse execution of the same v0.7.0 weights.
