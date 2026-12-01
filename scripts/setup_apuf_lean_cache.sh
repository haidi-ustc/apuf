#!/usr/bin/env bash
set -euo pipefail
PES_ROOT="$(cd "$(dirname "$0")" && pwd)"
CACHE="$PES_ROOT/.apuf-lean-cache"
PROJECT="$PES_ROOT/APUF-Lite-v0.6.4"
MODE="${1:-online}"

mkdir -p "$CACHE"
EXPECTED_TOOLCHAIN="$(cat "$PROJECT/lean-toolchain")"

if [ -f "$CACHE/lean-toolchain" ] && [ "$(cat "$CACHE/lean-toolchain")" != "$EXPECTED_TOOLCHAIN" ]; then
  echo "Central APUF cache toolchain mismatch." >&2
  echo "Existing: $(cat "$CACHE/lean-toolchain")" >&2
  echo "Expected: $EXPECTED_TOOLCHAIN" >&2
  exit 4
fi

if [ -d "$CACHE/.lake/packages/mathlib" ] && [ -f "$CACHE/lake-manifest.json" ]; then
  echo "Central APUF Mathlib cache already initialized: $CACHE"
  exit 0
fi

if [ "$MODE" = "offline" ]; then
  echo "Central cache is not initialized. No download attempted." >&2
  echo "Run 'bash scripts/setup_apuf_lean_cache.sh online' once when network is available." >&2
  exit 3
fi

command -v lake >/dev/null || { echo "Lake not found; install the pinned Lean toolchain first." >&2; exit 2; }
cp "$PROJECT/lean-toolchain" "$CACHE/lean-toolchain"
cp "$PROJECT/lakefile.lean" "$CACHE/lakefile.lean"

echo "[APUF CACHE] Initializing isolated Lake workspace: $CACHE"
(
  cd "$CACHE"
  lake update
  lake exe cache get
)

test -d "$CACHE/.lake/packages/mathlib"
test -f "$CACHE/lake-manifest.json"
echo "[APUF CACHE] Initialization complete."
