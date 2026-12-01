$ErrorActionPreference = "Stop"
$PesRoot = $PSScriptRoot
$Cache = Join-Path $PesRoot ".apuf-lean-cache"
$Project = Join-Path $PesRoot "APUF-Lite-v0.6.1"
$Mode = if ($args.Count -gt 0) { $args[0] } else { "online" }
$ExpectedToolchain = (Get-Content (Join-Path $Project "lean-toolchain") -Raw).Trim()

New-Item -ItemType Directory -Force -Path $Cache | Out-Null
$ToolchainFile = Join-Path $Cache "lean-toolchain"
if ((Test-Path $ToolchainFile) -and ((Get-Content $ToolchainFile -Raw).Trim() -ne $ExpectedToolchain)) {
    throw "Central APUF cache Lean toolchain mismatch."
}
if ((Test-Path (Join-Path $Cache ".lake/packages/mathlib")) -and (Test-Path (Join-Path $Cache "lake-manifest.json"))) {
    Write-Host "Central APUF Mathlib cache already initialized: $Cache"
    exit 0
}
if ($Mode -eq "offline") {
    throw "Central cache not initialized. Run scripts/setup_apuf_lean_cache.ps1 online once."
}
Copy-Item (Join-Path $Project "lean-toolchain") $Cache -Force
Copy-Item (Join-Path $Project "lakefile.lean") $Cache -Force
Push-Location $Cache
try {
    lake update
    if ($LASTEXITCODE -ne 0) { throw "lake update failed" }
    lake exe cache get
    if ($LASTEXITCODE -ne 0) { throw "Mathlib cache initialization failed" }
} finally {
    Pop-Location
}
Write-Host "Central APUF cache initialized: $Cache"
