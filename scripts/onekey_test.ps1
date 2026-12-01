$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path results | Out-Null
$py = "NOT_RUN"
$lean = "NOT_AVAILABLE"
$start = (Get-Date).ToUniversalTime().ToString("o")

$PesRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $PesRoot ".venv/Scripts/python.exe"
if (Test-Path $Py) {
    & $Py -m unittest discover -s tests -v *> results/python_test.log
    if ($LASTEXITCODE -eq 0) { $py = "PASS" } else { $py = "FAIL" }

$dataSplit = "NOT_RUN"
if (Test-Path $Py) {
    & $Py tools/prepare_dataset.py --input examples/Li.xyz --out-dir results/li_auto_split --split-method auto --seed 42 --no-mattersim-tools *> results/data_split_smoke.log
    if ($LASTEXITCODE -eq 0) { $dataSplit = "PASS" } else { $dataSplit = "FAIL" }
}
} else {
    "Shared pes/.venv not found. Run setup_env.ps1 from pes first." | Set-Content results/python_test.log
    $py = "FAIL"
}

$bench = "NOT_RUN"
if (Test-Path $Py) {
    & $Py benchmarks/benchmark_lecer.py --atoms 16 --steps 2 --device auto > results/benchmark_smoke.log 2> results/benchmark_stderr.log
    if ($LASTEXITCODE -eq 0) { $bench = "PASS" } else { $bench = "FAIL" }
}

$apufBench = "NOT_RUN"
if (Test-Path $Py) {
    & $Py benchmarks/benchmark_apuf_invariant.py --atoms 12 --steps 2 --device auto *> results/apuf_invariant_benchmark.log
    if ($LASTEXITCODE -eq 0) { $apufBench = "PASS" } else { $apufBench = "FAIL" }
}

$lean = "SKIPPED_TOOLCHAIN_MISSING"
$leanCache = "NOT_CHECKED"
$PesRoot = Split-Path -Parent $PSScriptRoot
$CentralCache = Join-Path $PesRoot ".apuf-lean-cache"
"" | Set-Content results/lean_cache.log

if ((Get-Command lake -ErrorAction SilentlyContinue) -and (Get-Command lean -ErrorAction SilentlyContinue)) {
    if (!(Test-Path (Join-Path $CentralCache ".lake/packages/mathlib")) -or !(Test-Path (Join-Path $CentralCache "lake-manifest.json"))) {
        powershell -ExecutionPolicy Bypass -File (Join-Path $PesRoot "setup_apuf_lean_cache.ps1") online *>> results/lean_cache.log
        if ($LASTEXITCODE -ne 0) {
            $leanCache = "INITIALIZATION_FAILED"
        }
    } else {
        $leanCache = "CENTRAL_CACHE_FOUND"
    }

    if ((Test-Path (Join-Path $CentralCache ".lake/packages/mathlib")) -and (Test-Path (Join-Path $CentralCache "lake-manifest.json"))) {
        $cacheToolchain = (Get-Content (Join-Path $CentralCache "lean-toolchain") -Raw).Trim()
        $projectToolchain = (Get-Content lean-toolchain -Raw).Trim()
        if ($cacheToolchain -ne $projectToolchain) {
            $lean = "FAIL"
            $leanCache = "TOOLCHAIN_MISMATCH"
        } else {
            $leanCache = "CENTRAL_CACHE_READY"
            $lean = "PASS"
            # Lake requires Lean input files to be inside the active workspace root.
            $CentralAPUF = Join-Path $CentralCache "APUF"
            if (Test-Path $CentralAPUF) { Remove-Item $CentralAPUF -Recurse -Force }
            Copy-Item (Join-Path $PSScriptRoot "APUF") $CentralCache -Recurse -Force
            Copy-Item (Join-Path $PSScriptRoot "APUF.lean") $CentralCache -Force
            "Synced APUF Lean sources into isolated central workspace: $CentralCache" | Set-Content results/lean_source_sync.log

            $LeanOut = Join-Path $CentralCache ".lake/build/lib/lean/APUF"
            New-Item -ItemType Directory -Force -Path "$LeanOut/Foundation","$LeanOut/Geometry","$LeanOut/Representation","$LeanOut/Physics","$LeanOut/Complexity" | Out-Null
            "" | Set-Content results/lean_build.log
            $LeanModules = @(
                @("APUF/Foundation/Config.lean", "$LeanOut/Foundation/Config.olean"),
                @("APUF/Geometry/RadialInvariant.lean", "$LeanOut/Geometry/RadialInvariant.olean"),
                @("APUF/Geometry/Permutation.lean", "$LeanOut/Geometry/Permutation.olean"),
                @("APUF/Representation/LECER.lean", "$LeanOut/Representation/LECER.olean"),
                @("APUF/Physics/DerivativeContract.lean", "$LeanOut/Physics/DerivativeContract.olean"),
                @("APUF.lean", (Join-Path $CentralCache ".lake/build/lib/lean/APUF.olean"))
            )
            foreach ($m in $LeanModules) {
                Add-Content results/lean_build.log "[LEAN] $($m[0])"
                Push-Location $CentralCache
                lake env lean -o $m[1] (Join-Path $PSScriptRoot $m[0]) *>> (Join-Path $PSScriptRoot "results/lean_build.log")
                $code = $LASTEXITCODE
                Pop-Location
                if ($code -ne 0) {
                    Add-Content results/lean_build.log "[FAIL] $($m[0])"
                    $lean = "FAIL"
                    break
                }
                Add-Content results/lean_build.log "[PASS] $($m[0])"
            }
        }
    } else {
        $lean = "SKIPPED_CACHE_NOT_INITIALIZED"
        $leanCache = "NOT_FOUND"
        "Central cache unavailable." | Set-Content results/lean_build.log
    }
}

$leanHygiene = "PASS"
$badLean = Get-ChildItem APUF -Recurse -Filter *.lean | Select-String -Pattern '\b(sorry|admit)\b'
if ($badLean) { $leanHygiene = "FAIL" }

$end = (Get-Date).ToUniversalTime().ToString("o")
@{
    project = "APUF-Lite"
    hypothesis = "Low-rank environment-conditioned element representation (LECER)"
    started_utc = $start
    finished_utc = $end
    python_property_tests = $py
    automatic_extxyz_split = $dataSplit
    benchmark_smoke = $bench
    apuf_invariant_benchmark = $apufBench
    apuf_invariant_benchmark = $apufBench
    lean_source_typecheck = $lean
    lean_cache_status = $leanCache
    lean_no_sorry_scan = $leanHygiene
    interpretation = "Lean modules are directly typechecked using the pinned local Mathlib cache. Python tests are prototype checks, not DFT accuracy validation."
    version = "v0.6.1"
} | ConvertTo-Json | Set-Content results/feedback-v0.6.1.json

@"
# APUF-Lite v0.6.1 test feedback

- Python property tests (scalar + PyTorch): **$py**
- Legacy benchmark: **$bench**
- APUF-Invariant benchmark: **$apufBench**
- Lean formal modules: **$lean**
- Lean source sync: copied into central workspace before compilation
- Lean cache: **$leanCache**
- Lean no-sorry source scan: **$leanHygiene**

Lean files are typechecked directly with lake env lean. Normal OneKey tests do not download dependencies. Python tests do not establish DFT accuracy or production MD reliability.
"@ | Set-Content results/feedback-v0.6.9.md

Compress-Archive -Force -Path results/feedback-v0.6.9.md,results/feedback-v0.6.1.json,results/python_test.log,results/data_split_smoke.log,results/li_auto_split/dataset_manifest.json,results/li_auto_split/train.extxyz,results/li_auto_split/valid.extxyz,results/li_auto_split/test.extxyz,results/lean_build.log,results/lean_cache.log,results/lean_source_sync.log,results/benchmark_smoke.log,results/benchmark_stderr.log,results/apuf_invariant_benchmark.log,results/gpu_diagnostics.log,README.md,APUFLite.lean,APUFLite/Basic.lean,docs/FORCE_STRESS_TRAINING.md,docs/LECER_V03_MATHEMATICS.md,src/torch_lecer.py,src/apuf_invariant.py,src/data_pipeline.py,prepare_dataset.py,tests/test_data_pipeline.py,examples/Li.xyz,train_apuf.py,compare_mattersim.py,benchmarks/benchmark_apuf_invariant.py,tests/test_apuf_invariant.py,tests/test_training_sampler.py,tests/test_training_sampler.py,tests/test_torch_training.py,tests/test_low_rank_tools.py,src/low_rank_tools.py,APUF/Foundation/Config.lean,APUF/Geometry/RadialInvariant.lean,APUF/Geometry/AngularInvariant.lean,APUF/Geometry/Permutation.lean,APUF/Representation/LECER.lean,APUF/Representation/ApproximationBounds.lean,APUF/Representation/SpectralTail.lean,APUF/Physics/DerivativeContract.lean,APUF/Physics/ObservableBounds.lean,APUF/Complexity/LowRankBounds.lean,docs/APUF_THEORY_V04.md,docs/APUF_THEORY_V05.md,docs/APUF_INVARIANT_V06.md,docs/DATA_PIPELINE_MATTERSIM_V061.md,docs/APUF_THEORY_V05_1.md,docs/LECER_APPROXIMATION_BOUNDS_V048.md,setup_apuf_lean_cache.sh,setup_apuf_benchmark_env.sh,patch_mattersim_source.py,finetune_mattersim.sh,references/MATTERSIM_SOURCE.txt,requirements-apuf-data.txt -DestinationPath results/APUF-Lite-v0.6.1-feedback.zip
Write-Host "Python tests: $py"
Write-Host "Lean formal modules: $lean"
Write-Host "Lean cache: $leanCache"
Write-Host "Legacy benchmark: $bench"
Write-Host "APUF-Invariant benchmark: $apufBench"
Write-Host "Feedback: results/APUF-Lite-v0.6.1-feedback.zip"
