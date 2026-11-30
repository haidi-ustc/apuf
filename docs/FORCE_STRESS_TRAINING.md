\
# Force and stress training contract

## One scalar energy

The model predicts one scalar `E_theta(R, Z, H)`. Forces and stress are derived
from this same differentiable energy:

`F_i = - dE_theta / d r_i`

For a symmetric infinitesimal strain `eps`, define
`E_eps = E_theta((I + eps) R, (I + eps) H)`. The tensile-positive stress
convention used here is:

`sigma = (1/V) d E_eps / d eps | eps=0`, with `V = abs(det(H))`.

## Implemented convention (APUF-Invariant, `src/apuf_invariant.py`)

- Geometry is row-vector: positions `R` are `[N,3]`, lattice vectors are the
  rows of `H`. A strain acts as `R' = R (I + eps)^T`, `H' = H (I + eps)^T`.
- `energy_force_stress` differentiates with respect to `eps_sym = (eps + eps^T)/2`
  and returns `sigma = (1/V) dE/d eps_sym` (symmetrized), `V = |det H|`.
- Units: eV/A^3. Sign: tensile positive. A compressed cell has negative
  diagonal stress; pressure is `P = -tr(sigma)/3`; `tr(sigma)/3 = dE/dV`.
- This is the convention of ASE `Atoms.get_stress(voigt=False)` and of the
  extxyz `stress="..."` key as read by ASE (9 values, no sign change).
  `train_apuf.py` compares model stress to those labels directly, with no
  conversion. Mapping from other sources:
  - VASP OUTCAR `in kB` row / reported pressure: compressive positive in kBar;
    multiply by `-0.1 GPa = -1/1602.1766 eV/A^3`.
  - Stress in GPa: divide by 160.21766.
  - Virial `W` (energy units): `sigma = -W / V`.

Machine checks (`tests/test_stress_convention.py`):

- `test_trace_over_three_equals_volume_derivative`: model `tr(sigma)/3` equals a
  finite-difference `dE/dV` under isotropic scaling of `R` and `H`.
- `test_shear_component_matches_symmetric_strain`: every off-diagonal component
  equals a finite difference along a symmetric shear strain.
- `test_compressed_volume_spring_has_negative_stress`: with an analytic energy
  `k (V - V0)^2 / (2 V0)`, `energy_force_stress` returns `k (V - V0)/V0 * I`,
  negative when compressed.
- `test_li_labels_are_tensile_positive_eV_per_A3` (no torch needed): on
  `examples/Li.xyz`, fitting `E(V)` across the 63 frames and regressing the
  label `tr(sigma)/3` on the fitted `dE/dV` gives slope 1.06, correlation 0.98.
  The labels therefore share the model's sign and units.

Run the same label check on any extxyz file with
`python -m src.stress_convention DATA.extxyz`; it prints the slope and the
convention it implies (exit code 0 only for the APUF/ASE convention). It needs
at least 8 labelled frames of one composition that span a range of volumes.

## Joint loss

`L = lambda_E L_E + lambda_F L_F + lambda_S L_S`.

- Energy loss: structure-level, with consistent reference energies.
- Force loss: atom/component masked MSE or Huber.
- Stress loss: structure/tensor-component masked MSE, eV/A^3 or GPa.
- Missing labels are masked, never filled with zero.
- Normalize units and sign conventions at ingestion, not inside the loss.

## PyTorch implementation contract

```python
# eps is a per-structure differentiable strain tensor
# eps_sym ensures a symmetric infinitesimal strain
# apply_strain must deform both positions and cells, then rebuild PBC neighbors
eps = torch.zeros((batch_size, 3, 3), device=device, requires_grad=True)
eps_sym = 0.5 * (eps + eps.transpose(-1, -2))
R_strained, H_strained = apply_strain(R, H, batch_index, eps_sym)
E = model(Z, R_strained, H_strained)
F = -torch.autograd.grad(E.sum(), R_strained, create_graph=True)[0]
dE_deps = torch.autograd.grad(E.sum(), eps, create_graph=True)[0]
V = torch.linalg.det(H).abs()
stress = dE_deps / V[:, None, None]
loss = (lambda_E * masked_energy_loss(E, E_ref, E_mask)
      + lambda_F * masked_force_loss(F, F_ref, F_mask)
      + lambda_S * masked_stress_loss(stress, S_ref, S_mask))
loss.backward()
```

`create_graph=True` is required for force/stress losses to train model parameters
through derivatives. Periodic neighbor lists must be rebuilt consistently under
strain; stale neighbor lists corrupt stress gradients near cutoff changes.

## Test limitations

The finite-difference tests prove that the stress is the strain derivative of
the model energy and that the sign and units match ASE-style labels. They do
not validate DFT accuracy; that needs validation-split stress MAE and
benchmark comparisons. The legacy `src/torch_lecer.py` prototype uses the same
formula but always applies periodic images with a fixed `image_range`.
