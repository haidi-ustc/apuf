# APUF-Lite v0.6.6: `--radial-scalars` (opt-in radial capacity)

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

- Flag off (default): v0.6.5 behaviour exactly. Parameter names, shapes and
  seeded initial values are unchanged, the energy is bitwise equal and
  derivatives match to float64 round-off. `tests/test_radial_scalars.py`
  checks this against a frozen copy, `tests/apuf_v065_reference.py`.
  Old checkpoints load unchanged.
- The flag is stored as `config["radial_scalars"]` in the checkpoint. A
  config without the key means off. `train_apuf.py` prints a `[MODEL]` line
  with the actual parameter count and flag.
- Flag-on tests cover rotation, translation and permutation invariance, and
  finite-difference forces and stress (diagonal and shear).

Raw densities are not normalized. At V/atom 8.4 A^3 a shell can hold on the
order of 10-20 neighbour-weights. If flag-on training is unstable, check
`mean_gradient_norm` first.
