# APUF-Invariant V0.6.0 — fast implementation specification

## Architecture

APUF-Invariant is a scalar-energy model that does not use explicit tensor
equivariant message-passing layers.

For each central atom i, it builds:
1. radial species-conditioned environment features (LECER low-rank branch);
2. K radial-weighted direction moments
   `M_i[k] = sum_(j,s) w_k(r_ijs) u_ijs`;
3. their Gram invariants
   `G_i[k,l] = M_i[k] dot M_i[l]`.

Because pair displacements are translation invariant and inner products are
preserved by orthogonal transformations, the Gram features are O(3)-invariant.
A shared scalar readout predicts atomic energies and total energy is their sum.

Forces and stress are derivatives of that one total energy. Stress uses the
prototype's tensile-positive convention:
`stress = (1/V) dE((I+eps)R,(I+eps)H)/d eps | eps=0`.

This is not an explicit E(3)-equivariant network. It obtains vector/tensor
outputs by differentiating an invariant scalar energy.

## Implementation status and limitations

- Supports atomic numbers 1..118 in the embedding table.
- Supports periodic cells through a fixed image shell.
- Supports joint energy/force/stress training from ASE extxyz labels.
- Uses dense atom-pair/image tensors in this first implementation:
  memory and work scale approximately as `O(N^2 * n_images * K)`.
  It is a fast research prototype for small/medium cells, not yet a production
  sparse-neighbor implementation for very large structures.
- Direction-moment Gram features are a compact angular descriptor, not a
  complete basis for all possible atomic environments.
- Long-range electrostatics, charge equilibration, magnetic degrees of freedom,
  and explicit dispersion are not included.
- Generalization to all elements/materials must be demonstrated with DFT data;
  supporting Z=1..118 in the embedding is not proof of universal accuracy.

## Training

Use extxyz structures with total energy and per-atom forces; stress is optional.
The model learns a single scalar energy and uses autograd for forces and stress.
Missing stress labels are skipped. Split by composition/structure family to
avoid leakage.

## MatterSim comparison based on the supplied source

The supplied source is MatterSim v1 code using M3GNet. Its pyproject requires
`torch>=2.2,<2.5` and `numpy<2`. The user's existing APUF environment uses
PyTorch 2.15+cu132, so MatterSim must NOT be installed into that environment.

V0.6 provides a separate `.venv-apuf-bench` with PyTorch 2.4.1 CUDA 12.4,
which is compatible with the user's NVIDIA 555.42.06 driver and meets
MatterSim's torch version range. The separate environment installs the
provided MatterSim source without touching `pes/.venv` or `.apuf-lean-cache`.

The uploaded MatterSim source archive contains source code only; it does not
contain the pretrained 1M/5M checkpoints. Supply a local checkpoint or use
the documented MatterSim checkpoint identifier (which may download weights).

## Fair comparison protocol

- Train APUF on `train.extxyz`, tune only on `valid.extxyz`.
- Evaluate APUF and MatterSim on the same held-out `test.extxyz`.
- Report energy MAE in eV/atom, force component MAE in eV/Å, stress component
  MAE in eV/Å^3, and warmed-up latency for E+F+stress.
- Record checkpoint identity, device, precision, cutoff, atom counts, and
  whether MatterSim was pretrained zero-shot or fine-tuned.
- Do not compare APUF trained on test labels against MatterSim zero-shot.


## Element coverage in the MatterSim comparison

The supplied MatterSim M3GNet implementation defaults `max_z=94`; the
checkpoint's saved model arguments determine its actual supported range.
APUF's embedding table accepts atomic numbers 1..118. For a fair direct
comparison, test only elements supported by both checkpoints and report the
tested element set. Do not interpret the wider APUF index range as evidence
that all 118 elements have been accurately trained.
