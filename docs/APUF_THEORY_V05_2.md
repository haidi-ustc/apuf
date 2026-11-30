# APUF Theory V0.5.2 — practical proof closure

## Scope decision

V0.5.2 closes only the mathematics needed to guide a first trainable model.
It deliberately does not formalize all of spectral decomposition or general
functional analysis.

## Theorem groups

### A. Geometry and representation
Reuse the previously compiled results:
- radial descriptors are invariant under distance-preserving transforms;
- radial total energy is invariant under atom relabeling;
- LECER zero-gate exactly recovers the baseline feature;
- the spectral-tail residual certificate is conditional.

### B. Energy, force and stress error
- energy: a feature residual bound plus a Lipschitz readout gives an atomic
  energy-error bound;
- force: a componentwise coordinate-derivative error bound gives a total
  Cartesian force-component L1 bound of `3*N*deltaF`;
- stress: a componentwise stress error bound gives a 3x3 tensor-component
  L1 bound of `9*deltaStress`.

The force/stress statements are conditional. They do not claim that an
energy-feature error alone controls derivatives.

### C. Complexity
For species count S, scalar width d, rank r, and edge count M:
- low-rank projection-table parameters: `S*d*r`;
- full projection-table parameters: `S*d*d`;
- low-rank edge projection operations proxy: `M*r`;
- full-width edge projection operations proxy: `M*d`.

When `r <= d`, low-rank counts are no larger. When `r < d` and the relevant
multipliers are positive, they are strictly smaller.

These are transparent arithmetic proxies, not a wall-clock speed theorem.
Actual speed must include neighbor construction, memory movement, kernel
efficiency, and force/stress higher-order autograd.

## What is intentionally not proved

- A full formal proof of Eckart–Young / SVD optimality.
- A theorem that a trained neural factorization reaches a chosen spectral tail.
- Force/stress error from feature-value error alone.
- A universal runtime speedup.

These would add substantial formalization effort without being necessary to
start model training. Established numerical linear algebra results and
matched experiments are sufficient for the first model iteration.

## Model decision

Freeze the theoretical core after this release unless experiments expose a
specific mathematical defect. Proceed to integrating LECER into a mature
E(3)-equivariant potential, injecting the correction only into scalar channels.
Train one scalar energy and derive energy, forces and stress consistently.


## Freeze criterion for the first trainable architecture

The first APUF architecture is considered mathematically specified when:
- the scalar energy is invariant under rigid motions and atom relabeling;
- LECER zero-gate recovery is exact;
- the low-rank projection table and edge-operation proxy bounds hold for
  `rank <= width`;
- energy error has a conditional feature/Lipschitz bound;
- force and stress component errors have explicit derivative-level bounds.

Do not delay model integration to formalize general SVD optimality or
universal neural-network approximation. Use standard numerical linear algebra
for truncated SVD and validate the assumptions on actual DFT environments.

The next implementation milestone is an integration adapter for a mature
E(3)-equivariant potential. Keep the scalar LECER branch optional (alpha gate),
train energy/forces/stress from one scalar energy, and benchmark baseline vs
LECER under matched settings.
