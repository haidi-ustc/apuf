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

The actual production implementation must document the row/column convention,
cell deformation convention, units, and sign mapping to the chosen DFT code.
Many atomistic packages report the opposite sign or a virial convention.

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

## Toy-test limitation

The included finite-difference stress helper is only a mathematical diagnostic
on a non-periodic toy energy. It does not implement periodic stress labels or
validate DFT accuracy. Production stress training requires cell-aware PBC,
consistent virial/stress conventions, and benchmark comparisons.
