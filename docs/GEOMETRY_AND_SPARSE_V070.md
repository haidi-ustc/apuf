# APUF-Lite v0.7.0 — radial/angular capacity and sparse inference

## Design goals

v0.7.0 targets two observed limitations of v0.6.9:

1. A single radial aggregate plus element-blind shell densities do not retain
   the distance distribution conditioned on neighbor species.
2. The dense `[N,N,S,3]` displacement and `[N,N,S,K]` radial tensors perform
   work for pairs outside the physical cutoff.

The release adds two invariant feature families and a sparse edge-list path.
It does not add deeper message-passing stacks or high-order equivariant
channels.

## 1. Species-conditioned radial shells

Let `g_k(r)` be the existing Gaussian shell basis and `f_c(r)` the cosine
cutoff. Let `b(Z_j) in R^R` be the learned neighbor-element embedding.

The v0.7 feature is

`D[i,k,r] = sum_(j,image) g_k(r_ij) f_c(r_ij) b_r(Z_j)`.

This produces a `[N,K,R]` descriptor. It preserves both distance-shell
information and neighbor-species identity in a factorized representation.
The flattened `K*R` values are concatenated to the radial readout.

The original LECER aggregate remains:

`s_i = sum_(j,image) f_c(r_ij) exp(-r_ij/decay) b(Z_j)`

and

`h_i = e(Z_i) + alpha U_(Z_i) tanh(s_i)`.

The new feature uses the same neighbor embedding table, so it introduces no
new species-specific parameter table. It enlarges the first radial readout
layer by `H*K*R` weights plus biases. For H=64, K=4, R=8, this is about 2,048
additional weights.

The element-blind radial scalar densities remain enabled and are retained as
a complementary low-cost radial baseline.

## 2. Second-order angular quadrupole invariants

The existing first angular moment is

`M[i,k] = sum_(j,image) a[i,j,image,k] u_ij`

with `u_ij = d_ij / |d_ij|`. Its Gram matrix `G1[k,l]=M[k].M[l]` captures
cross-correlations of polar direction moments, but can lose information when
opposite directions cancel.

v0.7 adds a traceless second moment:

`Q[i,k] = sum_(j,image) w[i,j,image,k] * (u_ij u_ij^T - I/3)`.

For an orthogonal transform `R`, `u' = R u`, so

`Q' = R Q R^T`.

The Frobenius product is invariant under orthogonal conjugation:

`<R Q_k R^T, R Q_l R^T>_F = <Q_k,Q_l>_F`.

Therefore the second Gram descriptor

`G2[k,l] = tr(Q_k^T Q_l)`

is O(3)-invariant. The trace-free subtraction removes the isotropic component
and emphasizes angular anisotropy. It remains parity-even and does not
distinguish mirror-related chiral environments.

The angular edge weights are also conditioned on both endpoint species by a
small factorization:

`beta_ijk = sigmoid(a[Z_i,k] + sum_r c[Z_i,k,r] d[Z_j,r])`.

The center factor has shape `K x R_a`, and the neighbor factor has shape
`R_a`; this adds `O(S*K*R_a + S*R_a)` parameters rather than a full
`S x S x K` table. With S=119, K=4 and angular rank 4, the two factor
tables add about 2,380 parameters. Rank zero disables this term and reproduces
the pre-v0.7 angular species-independent coefficients.

The angular readout receives `vec(G1)` and `vec(G2)`, adding `H/2*K^2`
weights for the second Gram block. It is a compact
second-order descriptor, not a complete ACE basis and not a guarantee of
unique reconstruction of every neighbor arrangement.

In the dense implementation, the six independent tensor components are
contracted from pair weights and displacement components without creating a
separate `[N,N,S,3]` unit-vector tensor. In the sparse implementation, only
edge-level unit vectors are created.

## 3. Sparse periodic neighbor-list execution

For a structure, ASE constructs directed edges `(i,j,S)` within
`cutoff + skin`, including periodic self-images but excluding only `(i=j,S=0)`.
The model recomputes differentiable displacements from current positions and
cell:

`d_e = r_i - (r_j + S_e H)`.

The physical cosine cutoff is still applied inside the model. The skin is a
neighbor-list buffer, not a larger physical cutoff. The current training path
caches one edge list per fixed structure. For MD or external inference on
updated coordinates/cells, the caller must rebuild the list when atoms have
moved by roughly `skin/2` or the cell has deformed enough to consume the skin;
a dynamic MD neighbor-list manager is not included in this release.

For a fixed training structure, the edge list is cached once and reused for
energy, force and strain derivatives. For MD or changing coordinates, rebuild
the list when atomic motion consumes the skin (the standard safe criterion is
a maximum displacement of about `skin/2`, with appropriate handling of cell
deformation).

Dense mode remains available as a reference backend:
`--neighbor-backend dense`. Production default is `sparse`.

Dense pair work scales approximately as
`O(N^2 * N_image * K * (R + R_a + 9))`, where R is the neighbor-species radial
rank and R_a is the center/neighbor angular-species rank.
Sparse feature work scales as `O(E*K*(R + R_a + 9) + N*K^2)` where E is the directed
neighbor-edge count. The benchmark builds the edge list before timing the model phases, matching
the training path where lists are cached. For a one-off prediction that must
build a graph from scratch, include graph-construction time separately. The
actual speedup depends on density, atom count, scatter-add efficiency and GPU
kernel overhead; it must be measured.

## 4. Checkpoint compatibility

New training defaults:
- `radial_scalars=True`
- `radial_species=True`
- `angular_quadrupole=True`
- `angular_species_rank=4` (set to zero to disable low-rank pair-species angular conditioning)

The flags are stored in checkpoint config. `model_from_config` defaults the
new flags to `False` when absent, preserving pre-v0.7 checkpoints and strict
state-dict loading. The new readout dimensions are therefore only used for
new checkpoints.

## 5. Verification

Tests compare dense and sparse paths for:
- total energy;
- forces;
- stress;
- rotation invariance;
- atom permutation invariance.

Finite-difference force/stress tests remain enabled. The new Lean module
formalizes the abstract Gram-preservation step for second-order tensor
moments, conditional on the tensor representation preserving its inner
product. The actual PyTorch tensor construction is covered by numerical
tests; it is not fully translated into Lean.

## 6. Recommended command

```bash
python -u train_apuf.py \
  --data data/Li.xyz \
  --split-dir results/auto_split \
  --epochs 40 \
  --max-steps-per-epoch 1500 \
  --batch-size 8 \
  --stress-per-batch 1 \
  --neighbor-backend sparse \
  --neighbor-skin 0.5 \
  --device cuda \
  --seed 42 \
  --out results/apuf_v070.pt
```

For a controlled ablation:
- `--no-radial-species`
- `--no-angular-quadrupole`
- `--neighbor-backend dense`

Do not attribute a speed gain to the sparse path until dense and sparse are
benchmarked on the same GPU, structures, model weights, precision and warmup.


## 7. Repeated inference and neighbor skin cache

`src/neighbors.py::CachedNeighborGraph` is used by the APUF ASE calculator in
`tools/compare_mattersim.py`. It stores the reference positions, cell, PBC and
edge list. It reuses the graph while the cell/PBC are unchanged and every atom
has moved by at most `skin/2`; it rebuilds if atom count changes, the cell or
PBC changes, or displacement exceeds that threshold.

The displacement test uses raw Cartesian coordinates. If an MD engine wraps
atoms across periodic boundaries, that may cause an unnecessary rebuild, but
is safe. The cache is conservative and does not try to infer minimum-image
displacements.

For a fresh, unrelated structure, graph construction is part of the inference
cost. For a trajectory with small frame-to-frame motion, the skin cache can
amortize neighbor construction over multiple force evaluations. The comparison
JSON reports neighbor rebuild count and cumulative graph-build time separately.
