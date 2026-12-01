#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p results
PY_STATUS="NOT_RUN"
PY_TEST_COUNT="0"
TRAIN_CLI_STATUS="NOT_RUN"
COMPARE_CLI_STATUS="NOT_RUN"
LEAN_STATUS="NOT_AVAILABLE"
START="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

PES_ROOT="$(cd "$ROOT/.." && pwd)"
PYTHON="${APUF_PYTHON:-$PES_ROOT/.venv/bin/python}"
if [ -x "$PYTHON" ]; then
  if "$PYTHON" -m unittest discover -s tests -v > results/python_test.log 2>&1; then
    PY_STATUS="PASS"
  else
    PY_STATUS="FAIL"
  fi
  PY_TEST_COUNT="$(grep -cE '^test_' results/python_test.log || true)"
else
  echo "Shared pes/.venv not found. Run scripts/install_apuf.sh from the project (or set APUF_PYTHON)." > results/python_test.log
  PY_STATUS="FAIL"
fi
if [ -x "$PYTHON" ]; then
  if "$PYTHON" train_apuf.py --help > results/train_cli_help.log 2>&1; then TRAIN_CLI_STATUS="PASS"; else TRAIN_CLI_STATUS="FAIL"; fi
  if "$PYTHON" benchmarks/compare_three_models.py --help > results/compare_three_models_help.log 2>&1; then
    COMPARE_CLI_STATUS="PASS"
  else
    COMPARE_CLI_STATUS="FAIL"
  fi
fi

DATA_SPLIT_STATUS="NOT_RUN"
if [ -x "$PYTHON" ]; then
  if "$PYTHON" tools/prepare_dataset.py --input examples/Li.xyz --out-dir results/li_auto_split --split-method auto --seed 42 --no-mattersim-tools > results/data_split_smoke.log 2>&1; then
    DATA_SPLIT_STATUS="PASS"
  else
    DATA_SPLIT_STATUS="FAIL"
  fi
fi

BENCH_STATUS="NOT_RUN"
APUF_BENCH_STATUS="NOT_RUN"
SPARSE_BENCH_STATUS="NOT_RUN"
if [ -x "$PYTHON" ]; then
  if "$PYTHON" benchmarks/benchmark_lecer.py --atoms 16 --steps 2 --device auto > results/benchmark_smoke.log 2> results/benchmark_stderr.log; then
    BENCH_STATUS="PASS"
  else
    BENCH_STATUS="FAIL"
  fi
  if "$PYTHON" benchmarks/benchmark_apuf_invariant.py --atoms 12 --steps 2 --device auto > results/apuf_invariant_benchmark.log 2> results/apuf_invariant_benchmark_stderr.log; then
    APUF_BENCH_STATUS="PASS"
  else
    APUF_BENCH_STATUS="FAIL"
  fi
  if "$PYTHON" benchmarks/benchmark_apuf_invariant.py --atoms 32 --steps 10 --warmup 3 --device auto --backend both > results/sparse_dense_benchmark.log 2>&1; then
    SPARSE_BENCH_STATUS="PASS"
  else
    SPARSE_BENCH_STATUS="FAIL"
  fi
fi

LEAN_STATUS="SKIPPED_TOOLCHAIN_MISSING"
LEAN_CACHE_STATUS="NOT_CHECKED"
PES_ROOT="$(cd "$ROOT/.." && pwd)"
CENTRAL_LEAN_CACHE="$PES_ROOT/.apuf-lean-cache"
: > results/lean_cache.log

if command -v lake >/dev/null 2>&1 && command -v lean >/dev/null 2>&1; then
  echo "CENTRAL_CACHE=$CENTRAL_LEAN_CACHE" >> results/lean_cache.log
  EXPECTED_TOOLCHAIN="$(cat "$ROOT/proof/lean-toolchain" 2>/dev/null || true)"

  # One-time bootstrap: create an isolated APUF Lake workspace under pes/.
  # This is the only branch that downloads dependencies; it runs only when absent.
  if [ ! -d "$CENTRAL_LEAN_CACHE/.lake/packages/mathlib" ] || [ ! -f "$CENTRAL_LEAN_CACHE/lake-manifest.json" ]; then
    echo "[CACHE] Central cache missing; initializing isolated APUF cache once." >> results/lean_cache.log
    LEAN_SETUP="$PES_ROOT/setup_apuf_lean_cache.sh"
    [ -f "$LEAN_SETUP" ] || LEAN_SETUP="$ROOT/proof/setup_apuf_lean_cache.sh"
    if bash "$LEAN_SETUP" online >> results/lean_cache.log 2>&1; then
      LEAN_CACHE_STATUS="CENTRAL_CACHE_INITIALIZED"
    else
      LEAN_CACHE_STATUS="INITIALIZATION_FAILED"
    fi
  else
    LEAN_CACHE_STATUS="CENTRAL_CACHE_FOUND"
  fi

  if [ -d "$CENTRAL_LEAN_CACHE/.lake/packages/mathlib" ] && [ -f "$CENTRAL_LEAN_CACHE/lake-manifest.json" ]; then
    CACHE_TOOLCHAIN="$(cat "$CENTRAL_LEAN_CACHE/lean-toolchain" 2>/dev/null || true)"
    if [ "$CACHE_TOOLCHAIN" != "$EXPECTED_TOOLCHAIN" ]; then
      echo "Toolchain mismatch: cache=$CACHE_TOOLCHAIN project=$EXPECTED_TOOLCHAIN" >> results/lean_cache.log
      LEAN_STATUS="FAIL"
      LEAN_CACHE_STATUS="TOOLCHAIN_MISMATCH"
    else
      LEAN_CACHE_STATUS="CENTRAL_CACHE_READY"
      mkdir -p "$CENTRAL_LEAN_CACHE/.lake/build/lib/lean/APUF/Foundation" \
               "$CENTRAL_LEAN_CACHE/.lake/build/lib/lean/APUF/Geometry" \
               "$CENTRAL_LEAN_CACHE/.lake/build/lib/lean/APUF/Representation" \
               "$CENTRAL_LEAN_CACHE/.lake/build/lib/lean/APUF/Physics" \
               "$CENTRAL_LEAN_CACHE/.lake/build/lib/lean/APUF/Complexity"
      : > results/lean_build.log
      : > results/lean_source_sync.log
      # Lake requires input files to be inside the active workspace root.
      # Sync only APUF's own theory sources into the isolated central workspace.
      rm -rf "$CENTRAL_LEAN_CACHE/APUF"
      cp -a "$ROOT/proof/APUF" "$CENTRAL_LEAN_CACHE/APUF"
      cp "$ROOT/proof/APUF.lean" "$CENTRAL_LEAN_CACHE/APUF.lean"
      echo "Copied $ROOT/proof/APUF and APUF.lean into $CENTRAL_LEAN_CACHE" >> results/lean_source_sync.log

      LEAN_STATUS="PASS"
      compile_lean() {
        local source="$1"
        local output="$2"
        echo "[LEAN] $source" >> results/lean_build.log
        if ! (cd "$CENTRAL_LEAN_CACHE" && lake env lean -o "$output" "$source") >> results/lean_build.log 2>&1; then
          LEAN_STATUS="FAIL"
          echo "[FAIL] $source" >> results/lean_build.log
          return 1
        fi
        echo "[PASS] $source" >> results/lean_build.log
      }
      compile_lean APUF/Foundation/Config.lean .lake/build/lib/lean/APUF/Foundation/Config.olean || true
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Geometry/RadialInvariant.lean .lake/build/lib/lean/APUF/Geometry/RadialInvariant.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Geometry/AngularInvariant.lean .lake/build/lib/lean/APUF/Geometry/AngularInvariant.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Geometry/QuadrupoleInvariant.lean .lake/build/lib/lean/APUF/Geometry/QuadrupoleInvariant.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Geometry/Permutation.lean .lake/build/lib/lean/APUF/Geometry/Permutation.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Representation/LECER.lean .lake/build/lib/lean/APUF/Representation/LECER.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Representation/ApproximationBounds.lean .lake/build/lib/lean/APUF/Representation/ApproximationBounds.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Representation/SpectralTail.lean .lake/build/lib/lean/APUF/Representation/SpectralTail.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Physics/DerivativeContract.lean .lake/build/lib/lean/APUF/Physics/DerivativeContract.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Physics/ObservableBounds.lean .lake/build/lib/lean/APUF/Physics/ObservableBounds.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF/Complexity/LowRankBounds.lean .lake/build/lib/lean/APUF/Complexity/LowRankBounds.olean || true
      fi
      if [ "$LEAN_STATUS" = "PASS" ]; then
        compile_lean APUF.lean .lake/build/lib/lean/APUF.olean || true
      fi
    fi
  else
    echo "Central cache unavailable; no successful Lean verification claimed." > results/lean_build.log
    LEAN_STATUS="SKIPPED_CACHE_NOT_INITIALIZED"
  fi
else
  echo "Lean/Lake not installed; formal source not compiled." > results/lean_build.log
  echo "SKIPPED: Lean/Lake not installed; APUF sources were not synchronized into the central workspace." > results/lean_source_sync.log
fi

LEAN_HYGIENE_STATUS="PASS"
if grep -R -nE '(^|[^[:alnum:]_])(sorry|admit)([^[:alnum:]_]|$)' proof/APUF proof/APUF.lean; then
  LEAN_HYGIENE_STATUS="FAIL"
fi

END="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
cat > results/feedback-v0.7.2.json <<EOF
{
  "project": "APUF-Lite",
  "version": "v0.7.2",
  "hypothesis": "APUF-Invariant: species-conditioned radial shells + first/second-order angular Gram invariants + sparse periodic edges",
  "started_utc": "$START",
  "finished_utc": "$END",
  "python_property_tests": "$PY_STATUS",
  "python_test_count": $PY_TEST_COUNT,
  "training_cli": "$TRAIN_CLI_STATUS",
  "three_model_compare_cli": "$COMPARE_CLI_STATUS",
  "three_model_training": "NOT_RUN_BY_ONEKEY",
  "training_progress": "one_record_per_epoch",
  "training_timing": "epoch_jsonl_csv_summary",
  "stress_training_cadence_default": "all_labelled_structures_per_batch",
  "stress_per_batch_default": "batch_size",
  "stress_loss_unit_option": "eV_A3|GPa",
  "common_comparison_loss": {"energy": 1.0, "force": 1.0, "stress": 0.1, "stress_unit": "GPa"},
  "three_model_comparison": "APUF+MatterSim-M3GNet+CHGNet_from_scratch",
  "max_steps_per_epoch_default": 1500,
  "effective_batch_size_default": 32,
  "epoch_only_console_output": true,
  "radial_species": true,
  "angular_quadrupole": true,
  "angular_species_rank": 4,
  "neighbor_backend_default": "sparse",
  "neighbor_skin_A": 0.5,
  "coverage_shuffle": "deterministic_cycle_without_replacement",
  "training_console_policy": "one JSON line per completed epoch; no per-step progress",
  "automatic_extxyz_split": "$DATA_SPLIT_STATUS",
  "mattersim_data_tools": "integrated_optional",
  "mattersim_validation_loader_patch": "included",
  "benchmark_smoke": "$BENCH_STATUS",
  "apuf_invariant_benchmark": "$APUF_BENCH_STATUS",
  "sparse_dense_benchmark": "$SPARSE_BENCH_STATUS",
  "lean_source_typecheck": "$LEAN_STATUS",
  "lean_cache_status": "$LEAN_CACHE_STATUS",
  "lean_no_sorry_scan": "$LEAN_HYGIENE_STATUS",
  "interpretation": "v0.7.2 harmonizes stress-loss units for APUF and adds a common-loss three-framework APUF/MatterSim/CHGNet comparison runner. OneKey checks the runner CLI; full model training must be launched with each framework's Python environment. GPU speed and DFT accuracy still require local experiments."
}
EOF

cat > results/feedback-v0.7.2.md <<EOF
# APUF-Lite v0.7.2 test feedback

- Started (UTC): $START
- Finished (UTC): $END
- Python property tests: **$PY_STATUS** ($PY_TEST_COUNT test cases)
- Training CLI: **$TRAIN_CLI_STATUS**
- Training output: one JSON status line per completed epoch; no per-step progress output
- Training shuffle: deterministic shuffled cycle, without replacement until all train frames are visited
- Effective batch size: 32 structures per optimizer update via gradient accumulation
- Radial representation: element-conditioned K x R Gaussian-shell features
- Angular representation: first-moment Gram + traceless second-moment Gram
- Neighbor execution: sparse ASE edge list (cutoff + skin); dense reference remains available
- Default stress supervision: every labelled structure in each optimizer batch
- Default common loss: E=1, F=1, S=0.1 with stress residual in GPa
- APUF supports `--stress-loss-unit eV_A3|GPa`; reported metrics stay in eV/A^3 and GPa
- Scheduler: ReduceLROnPlateau on normalized validation score
- Training timing: JSONL / CSV / summary.json
- Default speed profile: max 1500 structures per epoch
- Automatic extxyz split smoke: **$DATA_SPLIT_STATUS**
- Legacy LECER benchmark smoke: **$BENCH_STATUS**
- APUF-Invariant benchmark smoke (auto CUDA/CPU): **$APUF_BENCH_STATUS**
- Dense/sparse phase benchmark: **$SPARSE_BENCH_STATUS**
- New geometry: species-conditioned radial shells + low-rank species-conditioned angular weights + quadrupole Gram invariants
- Default inference/training neighbor backend: sparse ASE edge list
- Lean formal modules: **$LEAN_STATUS**
- Lean cache: **$LEAN_CACHE_STATUS**
- Lean no-sorry source scan: **$LEAN_HYGIENE_STATUS**

## Interpretation

- Python tests include the invariant model, force/stress finite differences, and extxyz parsing/split tests.
- The supplied Li.xyz sample contains 63 complete 32-atom frames plus one truncated trailing frame (3/32 atom rows); the splitter excludes and records that tail.
- Auto split uses chronological holdout for composition-dominated trajectory-like files; IID datasets can request random or stratified splitting.
- MatterSim integration reuses AtomsAdaptor, GraphConvertor, get_fixed_radius_bonding, and build_dataloader when run in the MatterSim benchmark environment.
- MatterSim integration is optional and uses the separately installed MatterSim package; no MatterSim training was run by this OneKey acceptance test.
- The auto-split manifest for Li contains 51 train / 6 valid / 6 test frames.
- Lean modules are compiled sequentially with lake env lean; no lake build release targets are invoked.
- APUF-Invariant uses radial LECER, species-conditioned radial shells, first/second-order angular Gram invariants and one scalar energy; force/stress are derivatives.
- Sparse mode uses directed ASE periodic edges and keeps the physical cutoff inside the differentiable model; the edge list is a cutoff+skin cache.
- Dense/sparse parity tests compare energy, force and stress; the new quadrupole Lean theorem proves the abstract inner-product-preserving Gram step, not the complete PyTorch graph.
- The MatterSim comparison environment remains separate from the APUF environment; pretrained weights and MatterSim fine-tuning are not part of this geometry/sparse acceptance run.
- No-sorry scan is a source hygiene check, not a proof of the theorems.
- The central cache is isolated under pes/.apuf-lean-cache and does not reuse or modify another project's Lake workspace.
- If the central Lean cache already exists, OneKey uses it offline. If absent, the first run initializes the pinned Mathlib workspace once; later runs reuse it without downloads.
- Before compilation, OneKey copies this version's proof/APUF and proof/APUF.lean sources inside the central workspace because Lake requires input files to be within the active workspace root.
- results/lean_cache.log and results/lean_source_sync.log record cache and source synchronization details.
- If an import or theorem fails, Lean records the actual compiler error in lean_build.log.
- With an initialized central cache, normal OneKey runs do not invoke lake update, lake build, or cache get.
- APUF Lean dependencies are isolated in pes/.apuf-lean-cache.
- Lean force/stress bounds are conditional on componentwise derivative-error assumptions; they do not infer those errors from energy error.
- Complexity theorems bound declared parameter and edge-operation proxies, not wall-clock runtime.
- Passing toy tests does not establish DFT accuracy, chemistry coverage, or production MD stability.
- Gradient accumulation increases effective batch size and reduces optimizer updates; per-structure forward/backward is still sequential, so it does not provide full vectorized GPU batching.
- Gradient accumulation reduces optimizer updates but still computes each structure's forward/force gradient sequentially; it is not vectorized GPU batching.
- Training tensors and labels are cached once on the selected device to reduce repeated ASE-to-Torch conversion.
- Validation errors are accumulated on device and synchronized once per split to avoid per-structure GPU synchronization.
- v0.7.2 common comparison profile uses MSE weights E=1, F=1, S=0.1 with stress in GPa for all three frameworks.
- APUF converts stress residuals to GPa only inside the loss; metrics remain in eV/A^3 and GPa.
- The common three-model runner uses all labelled stress samples per batch and train-only energy references.
- This comparison controls data, sampling budget and loss units, but optimizers, schedulers and model internals remain framework-native.

## Logs

- results/python_test.log
- results/train_cli_help.log
- results/compare_three_models_help.log
- results/data_split_smoke.log
- results/li_auto_split/dataset_manifest.json
- results/lean_build.log
- results/lean_cache.log
- results/lean_source_sync.log
- results/benchmark_smoke.log
- results/benchmark_stderr.log (runtime diagnostics)
- results/apuf_invariant_benchmark.log
- results/apuf_invariant_benchmark_stderr.log
- results/sparse_dense_benchmark.log
- results/gpu_diagnostics.log
- results/compare_three_models_help.log
- results/three_model_comparison.json (created by the three-model runner)

## Next actions

1. If Lean reports a missing import, inspect results/lean_build.log and verify the package-local Mathlib cache under .lake/packages/mathlib/.lake/build.
2. If Lean typechecking failed, inspect results/lean_build.log and correct theorem/API issues.
3. Run a multi-epoch DFT training experiment with the new radial-species and quadrupole features.
4. Compare dense and sparse backends on identical structures and GPU; record graph-build time separately.
5. Ablate radial_species and angular_quadrupole independently to identify which feature improves each observable.
6. Benchmark actual CUDA utilization, peak allocated/reserved memory, and structures/second on the RTX 4090 D.
7. Run benchmarks/compare_three_models.py with separate Python interpreters for APUF, MatterSim and CHGNet; inspect three_model_comparison.json.
EOF

python3 - <<'PY'
from pathlib import Path
import zipfile

root = Path(".")
out = root / "results" / "APUF-Lite-v0.7.2-feedback.zip"
include = [
    "results/feedback-v0.7.2.md",
    "results/feedback-v0.7.2.json",
    "results/python_test.log",
    "results/benchmark_cli_help.log",
    "results/compare_mattersim_help.log",
    "results/training_smoke.log",
    "results/environment_limits.log",
    "results/python_compile.log",
    "results/train_cli_help.log",
    "results/compare_three_models_help.log",
    "results/data_split_smoke.log",
    "results/li_auto_split/dataset_manifest.json",
    "results/lean_build.log",
    "results/lean_cache.log",
    "results/lean_source_sync.log",
    "results/benchmark_smoke.log",
    "results/benchmark_stderr.log",
    "results/apuf_invariant_benchmark.log",
    "results/apuf_invariant_benchmark_stderr.log",
    "results/sparse_dense_benchmark.log",
    "results/gpu_diagnostics.log",
    "results/training_timing.json",
    "README.md",
    "docs/GEOMETRY_AND_SPARSE_V070.md",
    "docs/THREE_MODEL_FAIR_COMPARISON_V072.md",
    "src/apuf_invariant.py",
    "src/neighbors.py",
    "train_apuf.py",
    "tools/compare_mattersim.py",
    "tools/diagnose_v071.py",
    "benchmarks/benchmark_apuf_invariant.py",
    "benchmarks/compare_three_models.py",
    "benchmarks/compare_mattersim_scratch.py",
    "benchmarks/compare_chgnet_scratch.py",
    "scripts/setup_chgnet_env.sh",
    "tests/test_stress_loss_units.py",
    "tests/test_three_model_protocol.py",
    "tests/test_apuf_invariant.py",
    "tests/test_sparse_geometry_v070.py",
    "tests/test_neighbor_builder.py",
    "tests/test_radial_scalars.py",
    "proof/APUF.lean",
    "proof/APUF/Geometry/AngularInvariant.lean",
    "proof/APUF/Geometry/QuadrupoleInvariant.lean",
]
missing = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel in include:
        path = root / rel
        if path.is_file():
            zf.write(path, rel)
        else:
            missing.append(rel)
print(f"[feedback zip] {out} ({out.stat().st_size} bytes), "
      f"{len(include)-len(missing)}/{len(include)} files")
if missing:
    print("[feedback zip] skipped files not produced by this run:")
    for rel in missing:
        print(" -", rel)
PY

echo
echo "Results in results/ ; feedback zip: results/APUF-Lite-v0.7.2-feedback.zip"
echo "PY=$PY_STATUS TRAIN_CLI=$TRAIN_CLI_STATUS LEAN=$LEAN_STATUS DATA_SPLIT=$DATA_SPLIT_STATUS"
echo "APUF_BENCH=$APUF_BENCH_STATUS SPARSE_DENSE_BENCH=$SPARSE_BENCH_STATUS COMPARE_CLI=$COMPARE_CLI_STATUS"
exit 0
