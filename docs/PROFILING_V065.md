# APUF-Lite v0.6.5: stress convention, phase profiling, angular-branch fold

## 1. Stress convention

Documented in `docs/FORCE_STRESS_TRAINING.md` ("Implemented convention") and
checked by `tests/test_stress_convention.py`. Summary: model stress
`(1/V) dE/d eps` in eV/A^3, tensile positive, identical to ASE / extxyz
`stress=` labels. The Li labels satisfy `tr(sigma)/3 = +1.06 dE/dV` (r = 0.98)
on the 63-frame sample, so `train_apuf.py` needs no conversion. No model or
training code changed for this item.

## 2. Benchmark phase breakdown

`benchmarks/benchmark_apuf_invariant.py` keeps its legacy summary lines
(`device=` ... `peak_memory_bytes=`) unchanged in content and order. The legacy
block times E+F+S inference via the uncached path, which rebuilds image shifts
per call (cell SVD + `.item()` host sync). Training does not use that path.

After the legacy block, the benchmark times the path `train_apuf.py` runs
(precomputed integer image shifts, `pbc` tuple):

| phase        | what is timed                                                |
|--------------|--------------------------------------------------------------|
| energy_only  | forward under `no_grad`                                      |
| ef_infer     | E+F, `create_graph=False`                                    |
| efs_infer    | E+F+S, `create_graph=False` (validation with stress)         |
| ef_train     | E+F, `create_graph=True`, loss `.backward()` to parameters   |
| efs_train    | E+F+S, `create_graph=True`, loss `.backward()`               |
| optimizer    | `clip_grad_norm_` + `AdamW.step`, once per update            |

The `cost_model` line combines them for one optimizer update with
`--batch-size` structures, of which `--stress-per-batch` carry the stress loss
(defaults 32 and 1, as in `train_apuf.py`):
`update = (B - s) * ef_train + s * efs_train + optimizer`.
Use `--no-phases` to print only the legacy block. Each phase has `--warmup`
untimed calls (default 3), then `--steps` timed calls.

Reading the numbers:

- Comparing `ef_infer` with the legacy `milliseconds_per_step` shows the cost of the
  per-call SVD/sync and the stress derivative on the uncached path.
- `efs_train / ef_train` is the marginal cost of a stress sample; it shows
  whether `--stress-per-batch 2` is affordable.
- At 32 atoms the GPU is expected to be launch/sync-bound rather than
  bandwidth-bound (pair tensors are about 32*32*27 entries). If
  `ms_per_call` hardly changes between `--atoms 16` and `--atoms 64`,
  speedups must come from fewer kernels or from batching structures, not from
  smaller tensors.

## 3. Micro-optimization: fold 1/|r| into the pair weight

The angular moments are `sum_{j,s} w[n,j,s,k] * dr/|dr|`. v0.6.4 built a unit-vector
tensor `[N,N,S,3]` and multiplied the masks into the `[N,N,S,K]` basis twice. v0.6.5 forms one
scalar per pair, `inside * cutoff_env / max(|dr|, 1e-8)` of shape `[N,N,S]`,
multiplies it into the basis once, and contracts directly with `dr`.

- The function is identical; only floating-point rounding differs.
  `tests/test_apuf_invariant.py::test_folded_angular_weight_matches_unit_vector_reference`
  compares energy, forces and strain gradient with the v0.6.4 formula in float64.
- Expected effect: one fewer pair-sized intermediate in forward, backward and
  `create_graph` double-backward, and fewer elementwise kernels per call.
  At 32 atoms this is a small effect, roughly a few percent on `ef_train` and
  `efs_train`. It is not the main lever. The gain should grow with N on CPU.
  If the measured change is within noise, the change is still harmless.
- Already in place and not changed: stress is computed only for the sampled
  `--stress-per-batch` structures (`compute_stress=do_stress`).
