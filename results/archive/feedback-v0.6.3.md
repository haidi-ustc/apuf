# APUF-Lite v0.6.3 test feedback

- Started (UTC): 2026-11-30T14:11:28Z
- Finished (UTC): 2026-11-30T14:11:56Z
- Python property tests: **PASS**
- Training CLI: **PASS**
- Training output: one JSON status line per completed epoch; no per-step progress output
- Effective batch size: 4 structures per optimizer update via gradient accumulation
- Training timing: JSONL / CSV / summary.json
- Default speed profile: max 1500 random structures per epoch; stress derivative every 4 structures
- Automatic extxyz split smoke: **PASS**
- Legacy LECER benchmark smoke: **PASS**
- APUF-Invariant benchmark smoke (auto CUDA/CPU): **PASS**
- Lean formal modules: **SKIPPED_TOOLCHAIN_MISSING**
- Lean cache: **NOT_CHECKED**
- Lean no-sorry source scan: **PASS**

## Interpretation

- Python tests include the invariant model, force/stress finite differences, and extxyz parsing/split tests.
- The supplied Li.xyz sample contains 63 complete 32-atom frames plus one truncated trailing frame (3/32 atom rows); the splitter excludes and records that tail.
- Auto split uses chronological holdout for composition-dominated trajectory-like files; IID datasets can request random or stratified splitting.
- MatterSim integration reuses AtomsAdaptor, GraphConvertor, get_fixed_radius_bonding, and build_dataloader when run in the MatterSim benchmark environment.
- The supplied MatterSim fine-tuning source has a validation-loader path typo; setup applies a documented one-line local patch so valid_data_path is used. The original bundled tar.gz is unchanged.
- The auto-split manifest for Li contains 51 train / 6 valid / 6 test frames.
- Lean modules are compiled sequentially with lake env lean; no lake build release targets are invoked.
- APUF-Invariant uses radial LECER plus Gram invariants of radial-weighted direction moments; energy is scalar and force/stress are derivatives.
- MatterSim source archive is included, but pretrained 1M/5M weights are not. Its torch<2.5 requirement is handled by the separate .venv-apuf-bench environment.
- No-sorry scan is a source hygiene check, not a proof of the theorems.
- The central cache is isolated under pes/.apuf-lean-cache and does not reuse or modify another project's Lake workspace.
- If the central Lean cache already exists, OneKey uses it offline. If absent, the first run initializes the pinned Mathlib workspace once; later runs reuse it without downloads.
- Before compilation, OneKey copies this version's APUF/ and APUF.lean sources inside the central workspace because Lake requires input files to be within the active workspace root.
- results/lean_cache.log and results/lean_source_sync.log record cache and source synchronization details.
- If an import or theorem fails, Lean records the actual compiler error in lean_build.log.
- With an initialized central cache, normal OneKey runs do not invoke lake update, lake build, or cache get.
- APUF Lean dependencies are isolated in pes/.apuf-lean-cache.
- Lean force/stress bounds are conditional on componentwise derivative-error assumptions; they do not infer those errors from energy error.
- Complexity theorems bound declared parameter and edge-operation proxies, not wall-clock runtime.
- Passing toy tests does not establish DFT accuracy, chemistry coverage, or production MD stability.
- Gradient accumulation increases effective batch size and reduces optimizer updates; per-structure forward/backward is still sequential, so it does not provide full vectorized GPU batching.
- Gradient accumulation reduces optimizer updates but still computes each structure's forward/force gradient sequentially; it is not vectorized GPU batching.
- Stress subsampling is an iteration-speed setting; compare validation/test errors against stress-every=1 before final production training.

## Logs

- results/python_test.log
- results/train_cli_help.log
- results/data_split_smoke.log
- results/li_auto_split/dataset_manifest.json
- results/lean_build.log
- results/lean_cache.log
- results/lean_source_sync.log
- results/benchmark_smoke.log
- results/benchmark_stderr.log (runtime diagnostics)
- results/apuf_invariant_benchmark.log
- results/apuf_invariant_benchmark_stderr.log
- results/gpu_diagnostics.log
- results/comparison.json (created when MatterSim checkpoint is supplied)

## Next actions

1. If Lean reports a missing import, inspect results/lean_build.log and verify the package-local Mathlib cache under .lake/packages/mathlib/.lake/build.
2. If Lean typechecking failed, inspect results/lean_build.log and correct theorem/API issues.
3. Integrate the scalar LECER branch into a tested equivariant baseline, injecting only into scalar irreps.
4. Benchmark parameter count, wall-clock latency, memory, and atoms/second against the baseline.
5. Evaluate on fixed, documented DFT test splits, including unseen chemical environments.
6. Jointly train energy, forces and stress from one differentiable energy; mask missing labels and normalize stress units/signs.
7. Compare low-rank and full-width branches at matched parameter count, data, and hardware.
