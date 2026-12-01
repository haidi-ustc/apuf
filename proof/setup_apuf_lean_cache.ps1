$ErrorActionPreference = "Stop"
$PesRoot = $PSScriptRoot
$Cache = Join-Path $PesRoot ".apuf-lean-cache"
$Mode = if ($args.Count -gt 0) { $args[0] } else { "online" }

# Locate the project: this script sits in proof/ inside the project and is also copied to the
# release root, so the directory name is never assumed.
function Find-Proof {
    param([string]$Root)
    $candidates = @($Root, (Split-Path $Root -Parent))
    $candidates += (Get-ChildItem -Directory -Path $Root -Filter "APUF-Lite-v*" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    foreach ($c in $candidates) {
        if (-not $c) { continue }
        if (Test-Path (Join-Path $c "proof/lakefile.lean")) { return (Join-Path $c "proof") }
        if (Test-Path (Join-Path $c "lakefile.lean")) { return $c }
    }
    return $null
}

$Proof = if ($env:APUF_PROOF) { $env:APUF_PROOF } else { Find-Proof -Root $PesRoot }
if (-not $Proof) { throw "Cannot locate the APUF-Lite proof directory (no lakefile.lean found)." }

$ExpectedToolchain = (Get-Content (Join-Path $Proof "lean-toolchain") -Raw).Trim()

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
    throw "Central cache not initialized. Run proof/setup_apuf_lean_cache.ps1 online once."
}
Copy-Item (Join-Path $Proof "lean-toolchain") $Cache -Force
Copy-Item (Join-Path $Proof "lakefile.lean") $Cache -Force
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
