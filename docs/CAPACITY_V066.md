# APUF-Lite v0.6.6-v0.6.7: radial scalar densities (`radial_scalars`)

Status: opt-in in v0.6.6; **default on since v0.6.7**. Opt out with
`train_apuf.py --no-radial-scalars` (or `APUFInvariant(radial_scalars=False)`)
to reproduce the v0.6.5 model exactly.

## Result that made it the default (v0.6.7)

Validation errors on Li. **All rows use the same sequential split
(6008/751/750), seed 42, lr 5e-4 and the same budget: 10 epochs x 1000
structures at batch 8 (1250 optimizer updates), on one GPU.** The one exception
is the "epoch-7 reference" row: it is the epoch-7 point of the earlier 20-epoch
batch-32 run, which had seen the same 10k structures but made fewer updates.
The flag-off batch-8 row is diagnostic run E3, launched with the default loss
weights. That makes it the matched control for the bold row; it was relayed
once with a lambda_E=10 lambda_F=1 label, which does not match the E3 command.
The constant-predictor baseline on this validation split is **0.224 eV/atom**.

| config | E MAE (eV/atom) | E / baseline | F MAE (eV/A) | S MAE (eV/A^3) |
|---|---|---|---|---|
| flag off, default weights (E3, matched control) | 0.1067 | 0.48 | 0.0527 | 0.0209 |
| flag off, default weights, epoch-7 reference (batch 32) | 0.116 | 0.52 | 0.060 | 0.022 |
| flag on, lambda_E=10 lambda_F=1 | 0.0418 | 0.19 | 0.0676 | 0.0106 |
| flag on, lambda_E=1 lambda_F=3 | 0.0389 | 0.17 | 0.0464 | 0.0098 |
| flag on, lambda_E=3 lambda_F=10 | 0.0373 | 0.17 | 0.0449 | 0.0099 |
| **flag on, default weights (lambda_E=1 lambda_F=10)** | **0.0282** | **0.13** | **0.0306** | **0.0069** |

Against the matched control (same weights, split, seed and budget), the flag
lowers validation MAE 3.8x for energy, 1.7x for forces and 3.0x for stress.
With the flag on, the default weights also beat every reweighting tried. The
flag-on/default curve was still improving at epoch 10 (E MAE 0.0598 at
epoch 4, 0.0387 at epoch 7, 0.0282 at epoch 10), so these are not converged
numbers. They come from a single seed and a single split.

## Always report energy next to the constant baseline

On the Li split (7509 frames -> 6008/751/750, sequential), predicting the
training-mean energy per atom for every frame gives an MAE of
**0.218 / 0.224 / 0.230 eV/atom** (train / valid / test). Labels span
E/atom -1.906..-0.241 and V/atom 8.4..41.2 A^3 in every split. A raw energy MAE
means nothing without this number; report `E MAE / 0.224` on validation
(1.0 = no better than a constant).

## Why the flag exists (measured)

v0.6.5 on Li reached a validation E MAE of about 0.11 eV/atom (0.49 of the
baseline) and stopped improving. The diagnostic matrix (seed 42, lr 5e-4)
measured:

| exp | change | E MAE | F MAE | S MAE | train E RMSE |
|---|---|---|---|---|---|
| E1 | lambda_E=10, lambda_F=1 | 0.1103 | 0.0834 | 0.0201 | 0.160 |
| E2 | overfit 256 frames, batch 8, lambda_E=10 | 0.1177 | 0.0650 | 0.0194 | 0.090 (plateau) |
| E3 | batch 8 (4x updates) | 0.1067 | 0.0527 | 0.0209 | 0.155 |
| E4 | random split | 0.1234 | 0.0623 | 0.0217 | - |

The model cannot fit even 256 training frames (E2), and loss weighting (E1),
more updates (E3) and the split (E4) do not remove the plateau, so the
limit is the model's features.
Structural cause: with one element, `env = pair_weight @ neighbor_basis(z)`
is rank 1, so the radial branch sees one number per atom,
`sum_j fc(r) exp(-r/decay)`, with a fixed shape. The angular branch only uses
Gram matrices of direction moments, which cancel in near-symmetric
environments.

## What the flag does

`APUFInvariant(..., radial_scalars=True)` / `train_apuf.py --radial-scalars`
appends K per-atom densities

`d[n,k] = sum_{j,s} g_k(|r_njs|) * fc(|r_njs|)`

to the radial readout input. Here `g_k` are the same K Gaussian shells used by
the angular branch (`--radial-channels`, centres `k*rc/(K+1)`, width
`rc/(K+1)`) and `fc` is the cosine cutoff. The readout's first layer grows from
`hidden+rank` to `hidden+rank+K` inputs, which adds `K*hidden` parameters
(256 with the defaults). The densities are rotation-, translation- and
permutation-invariant and smooth at the cutoff, so forces and stress stay
exact derivatives of one energy. They are element-blind; per-element
densities are future work for multi-element data.
The angular branch, including the v0.6.5 `1/|r|` fold, is unchanged.

- Flag off (`--no-radial-scalars`): v0.6.5 behaviour exactly. Parameter
  names, shapes and seeded initial values are unchanged, the energy is bitwise equal and
  derivatives match to float64 round-off. `tests/test_radial_scalars.py`
  checks this against a frozen copy, `tests/apuf_v065_reference.py`.
  Old checkpoints load unchanged through `model_from_config`.
- The mode is stored as `config["radial_scalars"]` in every checkpoint, and
  `code_version` (the VERSION string) is stored at the checkpoint's top level.
  Rebuild models with `src.apuf_invariant.model_from_config(config)`: a config
  without the key comes from before v0.6.6 and means off, even though the
  constructor default is now on. `tools/compare_mattersim.py` uses this helper.
  `train_apuf.py` prints a `[MODEL]` line with the actual parameter count and
  flag.
- Flag-on tests cover rotation, translation and permutation invariance, and
  finite-difference forces and stress (diagonal and shear).

Raw densities are not normalized. At V/atom 8.4 A^3 a shell can hold on the
order of 10-20 neighbour-weights. If flag-on training is unstable, check
`mean_gradient_norm` first.
