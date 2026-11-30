# APUF-Lite v0.6.4 feedback

- Generated UTC: 2026-11-30T14:37:07.306151+00:00
- Python unit tests: PASS (43 tests)
- Python compile check: PASS
- Training CLI: PASS
- Synthetic in-memory training smoke: PASS (2 epochs, effective batch 2, stress-per-batch 1, elemental reference initialization)
- CPU benchmark smoke: PASS (smoke only)
- Shell syntax: PASS
- Lean actual compilation: NOT_RUN (Lean/Lake unavailable in package-build environment)
- ASE/extxyz end-to-end I/O: NOT_RUN here (ASE unavailable)
- MatterSim training: NOT_RUN

## Main improvements

1. **Training shuffle:** deterministic shuffled-cycle sampler without replacement across epoch boundaries. With 6008 train frames and 1500 selected per epoch, the sampler covers all training structures in approximately four epochs instead of repeatedly drawing independent subsets.
2. **Batch size:** default effective batch 32 rather than 128. At 1500 structures this gives about 47 optimizer updates per epoch instead of about 12 at batch 128. This remains gradient accumulation, not vectorized GPU batching.
3. **Stress supervision:** one stress-labelled structure per optimizer batch by default. Energy and force are trained on every selected structure; validation evaluates all available stress labels.
4. **Learning-rate stability:** AdamW starts at 5e-4 with ReduceLROnPlateau, factor 0.5, patience 3, minimum 5e-5.
5. **Unified checkpoint score:** normalized Energy/Force/Stress validation MAEs select one best checkpoint, instead of selecting different epochs independently for each metric.
6. **Elemental reference initialization:** fit `E ~= sum_Z n_Z * mu_Z` by least squares on the training split, initialize a trainable per-element atomic-energy offset, and learn environment-dependent residuals. This should reduce the large initial absolute-energy offset, especially for single-element data.
7. **Throughput:** cache structures/labels and periodic image shifts once; avoid per-forward cell SVD and per-structure validation CUDA synchronization.
8. **Diagnostics:** log actual device, CUDA build, GPU name, allocated/reserved peak memory, gradient norm, learning rate, sample coverage and timing once per epoch.

## Reading the user's V0.6.3 log

- 1500 structures/epoch with effective batch 128 means only about 12 optimizer updates per epoch; default 32 gives about 47.
- The current training order was already shuffled once per epoch, but independent random subsets did not guarantee full coverage. V0.6.4 uses a shuffled cycle sampler.
- Validation energy MAE fell from 1.415 to 0.221 eV/atom by epoch 6, but this is still high for a useful Li potential and requires further training/data checks.
- Force MAE improved to 0.073 eV/A by epoch 7.
- Stress validation fluctuated; the new per-batch stress sampler increases predictable stress supervision frequency. Verify the stress sign/unit convention against the dataset.

## Verification boundaries

- CPU benchmark is only a smoke test; no RTX 4090 throughput claim.
- Lean sources were not changed, but Lean compilation was not run in this package-build environment.
- ASE is not installed here, so the real extxyz path must be exercised by the user's OneKey.
- MatterSim training and APUF-vs-MatterSim comparison were not run.
- Gradient accumulation does not equal true vectorized multi-structure GPU batching.
