$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Get-Command lean -ErrorAction SilentlyContinue)) { throw "Install pinned Lean 4 with elan first." }
if (!(Get-Command lake -ErrorAction SilentlyContinue)) { throw "Lake is missing." }
Write-Host "[1/3] Resolve pinned Mathlib manifest (one-time network operation)"
lake update
if ($LASTEXITCODE -ne 0) { throw "lake update failed" }
Write-Host "[2/3] Download Mathlib compiled cache (one-time network operation)"
lake exe cache get
if ($LASTEXITCODE -ne 0) { throw "Mathlib cache download failed" }
Write-Host "[3/3] Typecheck modular APUF theory"
powershell -ExecutionPolicy Bypass -File .\onekey_test.ps1
if ($LASTEXITCODE -ne 0) { throw "OneKey failed" }
$report = Get-Content .\results\feedback-v0.4.1.json -Raw | ConvertFrom-Json
if ($report.lean_source_typecheck -ne "PASS") { throw "Lean modules did not PASS: $($report.lean_source_typecheck)" }
Write-Host "APUF Theory Lean verification PASS."
