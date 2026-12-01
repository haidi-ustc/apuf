#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p results
PY_STATUS="NOT_RUN"
TRAIN_CLI_STATUS="NOT_RUN"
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
else
  echo "Shared pes/.venv not found. Run install_apuf.sh from the project or pes folder." > results/python_test.log
  PY_STATUS="FAIL"
fi
if [ -x "$PYTHON" ]; then
  if "$PYTHON" train_apuf.py --help > results/train_cli_help.log 2>&1; then TRAIN_CLI_STATUS="PASS"; else TRAIN_CLI_STATUS="FAIL"; fi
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
fi

LEAN_STATUS="SKIPPED_TOOLCHAIN_MISSING"
LEAN_CACHE_STATUS="NOT_CHECKED"
PES_ROOT="$(cd "$ROOT/.." && pwd)"
CENTRAL_LEAN_CACHE="$PES_ROOT/.apuf-lean-cache"
: > results/lean_cache.log

if command -v lake >/dev/null 2>&1 && command -v lean >/dev/null 2>&1; then
  echo "CENTRAL_CACHE=$CENTRAL_LEAN_CACHE" >> results/lean_cache.log
  EXPECTED_TOOLCHAIN="$(cat "$ROOT/lean-toolchain" 2>/dev/null || true)"

  # One-time bootstrap: create an isolated APUF Lake workspace under pes/.
  # This is the only branch that downloads dependencies; it runs only when absent.
  if [ ! -d "$CENTRAL_LEAN_CACHE/.lake/packages/mathlib" ] || [ ! -f "$CENTRAL_LEAN_CACHE/lake-manifest.json" ]; then
    echo "[CACHE] Central cache missing; initializing isolated APUF cache once." >> results/lean_cache.log
    if bash "$PES_ROOT/setup_apuf_lean_cache.sh" online >> results/lean_cache.log 2>&1; then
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
      cp -a "$ROOT/APUF" "$CENTRAL_LEAN_CACHE/APUF"
      cp "$ROOT/APUF.lean" "$CENTRAL_LEAN_CACHE/APUF.lean"
      echo "Copied $ROOT/APUF and APUF.lean into $CENTRAL_LEAN_CACHE" >> results/lean_source_sync.log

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
if grep -R -nE '(^|[^[:alnum:]_])(sorry|admit)([^[:alnum:]_]|$)' APUF APUF.lean; then
  LEAN_HYGIENE_STATUS="FAIL"
fi

END="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
cat > results/feedback-v0.6.9.json <<EOF
{
  "project": "APUF-Lite",
  "version": "v0.6.9",
  "hypothesis": "APUF-Invariant: radial LECER plus angular Gram invariants with scalar energy output",
  "started_utc": "$START",
  "finished_utc": "$END",
  "python_property_tests": "$PY_STATUS",
  "training_cli": "$TRAIN_CLI_STATUS",
  "training_progress": "one_record_per_epoch",
  "training_timing": "epoch_jsonl_csv_summary",
  "stress_training_cadence_default": "one_per_optimizer_batch",
  "max_steps_per_epoch_default": 1500,
  "effective_batch_size_default": 32,
  "epoch_only_console_output": true,
  "coverage_shuffle": "deterministic_cycle_without_replacement",
  "training_console_policy": "one JSON line per completed epoch; no per-step progress",
  "automatic_extxyz_split": "$DATA_SPLIT_STATUS",
  "mattersim_data_tools": "integrated_optional",
  "mattersim_validation_loader_patch": "included",
  "benchmark_smoke": "$BENCH_STATUS",
  "apuf_invariant_benchmark": "$APUF_BENCH_STATUS",
  "lean_source_typecheck": "$LEAN_STATUS",
  "lean_cache_status": "$LEAN_CACHE_STATUS",
  "lean_no_sorry_scan": "$LEAN_HYGIENE_STATUS",
  "interpretation": "APUF-Invariant is a non-explicitly-equivariant invariant scalar-energy prototype. MatterSim source is bundled without pretrained weights; comparison requires the separate benchmark environment and a checkpoint. Python tests are not DFT validation."
}
EOF

cat > results/feedback-v0.6.9.md <<EOF
# APUF-Lite v0.6.9 test feedback

- Started (UTC): $START
- Finished (UTC): $END
- Python property tests: **$PY_STATUS**
- Training CLI: **$TRAIN_CLI_STATUS**
- Training output: one JSON status line per completed epoch; no per-step progress output
- Training shuffle: deterministic shuffled cycle, without replacement until all train frames are visited
- Effective batch size: 32 structures per optimizer update via gradient accumulation
- Stress supervision: one labelled structure per optimizer batch by default
- Scheduler: ReduceLROnPlateau on normalized validation score
- Training timing: JSONL / CSV / summary.json
- Default speed profile: max 1500 structures per epoch
- Automatic extxyz split smoke: **$DATA_SPLIT_STATUS**
- Legacy LECER benchmark smoke: **$BENCH_STATUS**
- APUF-Invariant benchmark smoke (auto CUDA/CPU): **$APUF_BENCH_STATUS**
- Lean formal modules: **$LEAN_STATUS**
- Lean cache: **$LEAN_CACHE_STATUS**
- Lean no-sorry source scan: **$LEAN_HYGIENE_STATUS**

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
- Training tensors and labels are cached once on the selected device to reduce repeated ASE-to-Torch conversion.
- Validation errors are accumulated on device and synchronized once per split to avoid per-structure GPU synchronization.
- Stress supervision uses one labelled structure per optimizer batch by default; compare against denser stress supervision before production training.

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
3. Run a multi-epoch DFT training experiment and inspect the normalized validation score and per-task errors.
4. Compare batch sizes 16, 32 and 64 with identical seeds and data splits.
5. Compare one stress sample per batch against two samples per batch; retain the setting that improves stress without destabilizing energy/force.
6. Benchmark actual CUDA utilization, peak allocated/reserved memory, and structures/second on the RTX 4090 D.
7. Compare APUF and MatterSim on the same held-out DFT structures and identical E/F/stress metrics.
EOF

python3 - <<'PY'
from pathlib import Path
import zipfile
root = Path(".")
out = root / "results" / "APUF-Lite-v0.6.9-feedback.zip"
include = [
    "results/feedback-v0.6.9.md",
    "results/feedback-v0.6.9.json",
    "results/python_test.log",
    "results/data_split_smoke.log",
    "results/li_auto_split/dataset_manifest.json",
    "results/li_auto_split/train.extxyz",
    "results/li_auto_split/valid.extxyz",
    "results/li_auto_split/test.extxyz",
    "results/lean_build.log",
    "results/lean_cache.log",
    "results/lean_source_sync.log",
    "results/benchmark_smoke.log",
    "results/benchmark_stderr.log",
    "results/gpu_diagnostics.log",
    "README.md",
    "lean-legacy/APUFLite.lean",
    "lean-legacy/APUFLite/Basic.lean",
    "docs/FORCE_STRESS_TRAINING.md",
    "docs/archive/LECER_V03_MATHEMATICS.md",
    "src/torch_lecer.py",
    "tests/test_torch_training.py",
    "tests/test_low_rank_tools.py",
    "src/low_rank_tools.py",
    "benchmarks/benchmark_lecer.py",
    "requirements.txt",
    "requirements-apuf-data.txt",
    "APUF.lean",
    "APUF/Foundation/Config.lean",
    "APUF/Geometry/RadialInvariant.lean",
    "APUF/Geometry/Permutation.lean",
    "APUF/Representation/LECER.lean",
    "APUF/Representation/ApproximationBounds.lean",
    "APUF/Representation/SpectralTail.lean",
    "APUF/Physics/DerivativeContract.lean",
    "APUF/Physics/ObservableBounds.lean",
    "APUF/Complexity/LowRankBounds.lean",
    "docs/archive/APUF_THEORY_V04.md",
    "docs/archive/APUF_THEORY_V05.md",
    "docs/archive/APUF_THEORY_V05_2.md",
    "docs/archive/APUF_THEORY_V05_1.md",
    "docs/archive/LECER_APPROXIMATION_BOUNDS_V048.md",
    "scripts/setup_apuf_lean_cache.sh",

    "src/apuf_invariant.py",
    "src/data_pipeline.py",
    "tools/prepare_dataset.py",
    "tests/test_data_pipeline.py",
    "examples/Li.xyz",
    "tests/test_apuf_invariant.py",
    "train_apuf.py",
    "tools/compare_mattersim.py",
    "benchmarks/benchmark_apuf_invariant.py",
    "APUF/Geometry/AngularInvariant.lean",
    "docs/APUF_INVARIANT_V06.md",
    "docs/DATA_PIPELINE_MATTERSIM_V061.md",
    "docs/archive/TRAINING_PERFORMANCE_V062.md",
    "references/MATTERSIM_SOURCE.txt",
    "scripts/setup_apuf_benchmark_env.sh",
    "tools/patch_mattersim_source.py",
    "scripts/finetune_mattersim.sh",
    "results/apuf_invariant_benchmark.log",
    "results/apuf_invariant_benchmark_stderr.log",
    "requirements-apuf-data.txt",
    "results/train_cli_help.log",
    "scripts/install_apuf.sh",
    "results/training_timing.json",
    "results/mattersim_finetune/finetune.log",
    "results/mattersim_finetune/timing.json",
    "results/apuf_invariant.pt.training.jsonl",
    "results/apuf_invariant.pt.training.csv",
    "docs/archive/TRAINING_PERFORMANCE_V063.md",
    "tests/test_training_sampler.py",
    "docs/TRAINING_OPTIMIZATION_V064.md",
    "tests/test_elemental_baseline.py",
]

missing = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel in include:
        p = root / rel
        if p.is_file():
            zf.write(p, rel)
        else:
            missing.append(rel)
print(f"[feedback zip] {out} ({out.stat().st_size} bytes), {len(include) - len(missing)} files")
if missing:
    print(f"[feedback zip] {len(missing)} entries were not produced by this run:")
    for rel in missing:
        print(f"  - {rel}")
PY

echo
echo "Results in results/ ; feedback zip: results/APUF-Lite-v0.6.9-feedback.zip"
echo "PY=$PY_STATUS TRAIN_CLI=$TRAIN_CLI_STATUS LEAN=$LEAN_STATUS DATA_SPLIT=$DATA_SPLIT_STATUS"
exit 0
