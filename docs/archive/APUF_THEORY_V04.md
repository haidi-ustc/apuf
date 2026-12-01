# APUF-Theory v0.4 — minimal mathematically constrained potential model

## Design objective

Build a trainable, faster general-purpose interatomic potential, not a large
formal-methods project. Mathematics is used to constrain model construction;
Lean verifies selected structural properties; experiments decide accuracy and
speed.

## Model

For a finite atom type `Atom`, species type `Species`, and point type `Point`,
a configuration is `(position : Atom -> Point, element : Atom -> Species)`.

A scalar radial environment is:

`s_i[a] = sum_{j != i} c(dist(r_i,r_j)) * b_a(Z_j)`.

LECER adds a low-rank scalar correction:

`h_i[k] = e_{Z_i}[k] + alpha * sum_{a<r} U[Z_i,k,a] g(s_i[a])`.

The atom energy readout is a scalar function of invariant scalar features.
Total energy is the finite sum of atomic energies.

For an E(3)-equivariant backbone, inject this correction only into `0e`
(scalar) channels. Do not add scalar values directly to vector/tensor irreps.

## Lean modules in this release

- `Foundation/Config`: finite configuration abstraction.
- `Geometry/RadialInvariant`: radial descriptor invariance under any
  distance-preserving map.
- `Geometry/Permutation`: finite-sum permutation invariance.
- `Representation/LECER`: zero-gate recovery and parameter-count inequality.
- `Physics/DerivativeContract`: force and tensile-positive stress definitions
  as derivatives of one scalar energy.

The force/stress file formalizes the derivative contract, not a theorem that
an arbitrary neural implementation computes the correct derivatives. The
latter is checked by autograd-vs-finite-difference tests and later by DFT data.

## Complexity

For species count S, scalar width d, low rank r:
- per-species projection parameters: S*d*r;
- full-width square projection parameters: S*d*d;
- when r <= d, low-rank table count is no greater than full-width count.

This count is exact for the declared table shapes. It is not a runtime proof.
Runtime depends on edge count, memory layout, kernels and autograd order.

## Training contract

One scalar energy generates:
`F_i = -grad_{r_i} E`
and
`sigma = (1/V) dE((I+eps)R,(I+eps)H)/d eps | eps=0`.

Train with:
`L = lambda_E L_E + lambda_F L_F + lambda_S L_S`.

Mask missing labels. Apply strain to both coordinates and cell. Rebuild periodic
neighbors under strain. Normalize units and stress sign conventions before
training.

## Required experiments

Compare baseline, low-rank LECER, and full-width environment branch under the
same data, DFT protocol, split, optimizer budget and hardware. Report:
energy/force/stress errors, held-out composition/environment errors, parameter
count, latency, peak memory and atoms/s.

Do not claim LECER is faster until these measurements support it.


## Theorem map and proof strength

| Lean module | Formal statement | Strength / boundary |
|---|---|---|
| `Geometry/RadialInvariant` | radial environment unchanged by a distance-preserving map | proves generic isometry invariance; Euclidean rigid-motion instantiation is a separate specialization |
| `Geometry/RadialInvariant` | radial total energy invariant under atom relabeling | proves finite-system permutation invariance for the declared radial model |
| `Representation/LECER` | alpha=0 recovers the base feature exactly | exact algebraic theorem |
| `Representation/LECER` | low-rank table parameter count <= full-width table when rank<=width | exact finite parameter-count inequality |
| `Physics/DerivativeContract` | force/stress are defined from derivatives of the same scalar energy | formalizes the contract; not a proof of PyTorch implementation correctness |

The derivative contract is intentionally not advertised as a deep theorem:
the important engineering validation is autograd/finite-difference agreement,
followed by DFT force and stress validation. A later formalization can prove
the chain-rule covariance theorem for differentiable invariant energies.


## Build integration invariant (v0.4.7)

Lake's `lake env lean` requires the input source file to be contained in the
active workspace root. The isolated cache is the active workspace, so OneKey
copies `APUF/` and `APUF.lean` into that workspace before compiling. This is a
build-system constraint, not a mathematical theorem. The synchronized source
snapshot is recorded in `results/lean_source_sync.log`.
