# APUF-Lite v0.3 — LECER mathematical specification

V0.3 tests one low-cost hypothesis: a low-rank scalar environment correction
on top of an existing energy model. It adds no second graph, Transformer,
charge solver, or learned long-range branch.

For atom i:
`s_i[a] = sum_{j != i} c(r_ij) b_a(Z_j)`, where `r_ij = ||r_i-r_j||`.
`delta h_i = alpha U_{Z_i} tanh(s_i)`.
`E_theta(R,Z,H) = sum_i epsilon_theta(e_{Z_i} + delta h_i, s_i)`.

Inject the correction only into scalar (`0e`) channels of an E(3)-equivariant
backbone. A scalar must not be added directly to vector or higher-order irreps.

## Invariance argument

For orthogonal Q and translation t:
`||(Q r_i+t) - (Q r_j+t)|| = ||r_i-r_j||`.
If radial functions depend only on distance, species labels are unchanged,
and neighbor lists are transformed consistently, every radial contribution
and hence the scalar environment descriptor is unchanged. A scalar readout
therefore gives invariant atomic and total energies.

This proves the scalar radial branch, not the equivariance of a full tensor
backbone or periodic-image bookkeeping.

## Complexity

Let N be atoms, M neighbor edges, d scalar width, r low-rank width:
- per-element projection storage: O(|Z| d r); shared projection: O(d r);
- edge aggregation: O(M r), if radial features already exist;
- post-aggregation projection: O(N d r).

This is asymptotic accounting, not a speedup proof. Benchmark latency, memory,
and atoms/s against both baseline and full-width environment MLP at matched
hardware, data, batch shape and optimizer budget.

## Force and stress

One scalar energy generates all observables:
`F_i = -dE/dr_i`.
For symmetric infinitesimal strain eps, deform positions and cell:
`E_eps = E((I+eps)R, (I+eps)H)`.
Tensile-positive stress:
`sigma = (1/V) dE_eps/deps | eps=0`, `V=abs(det(H))`.
Joint objective: `L = lambda_E L_E + lambda_F L_F + lambda_S L_S`.
Mask missing labels. Rebuild periodic neighbors under strain. Normalize stress
units and sign conventions at data ingestion.
