#!/usr/bin/env bash
# Warm (online) or reuse (offline) the isolated APUF Lean/Mathlib cache.
#
#   bash proof/setup_apuf_lean_cache.sh online     # once, needs network
#   bash proof/setup_apuf_lean_cache.sh            # offline afterwards
#
# The script lives in proof/ inside the project and is also copied to the release root, so it
# locates the project itself instead of assuming a fixed directory name (it used to hardcode
# APUF-Lite-v0.6.4 and silently broke on every later release).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:-online}"

find_project() {
  local c
  for c in "$HERE" "$HERE/.." "$HERE/../.."; do
    if [ -f "$c/proof/lakefile.lean" ]; then (cd "$c" && pwd); return 0; fi
    if [ -f "$c/lakefile.lean" ]; then (cd "$c" && pwd); return 0; fi
  done
  for c in "$HERE"/APUF-Lite-v*/; do
    [ -d "$c" ] || continue
    if [ -f "$c/proof/lakefile.lean" ]; then (cd "$c" && pwd); return 0; fi
    if [ -f "$c/lakefile.lean" ]; then (cd "$c" && pwd); return 0; fi
  done
  return 1
}

PROJECT="${APUF_PROJECT:-$(find_project || true)}"
[ -n "${PROJECT:-}" ] || { echo "Cannot locate the APUF-Lite project (no proof/lakefile.lean found)." >&2; exit 2; }

PROOF_DIR="$PROJECT/proof"
[ -f "$PROOF_DIR/lakefile.lean" ] || PROOF_DIR="$PROJECT"   # pre-0.6.9 layout
CACHE="${APUF_LEAN_CACHE:-$(cd "$PROJECT/.." && pwd)/.apuf-lean-cache}"

mkdir -p "$CACHE"
EXPECTED_TOOLCHAIN="$(cat "$PROOF_DIR/lean-toolchain")"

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
  echo "Run 'bash proof/setup_apuf_lean_cache.sh online' once when network is available." >&2
  exit 3
fi

command -v lake >/dev/null || { echo "Lake not found; install the pinned Lean toolchain first." >&2; exit 2; }
cp "$PROOF_DIR/lean-toolchain" "$CACHE/lean-toolchain"
cp "$PROOF_DIR/lakefile.lean" "$CACHE/lakefile.lean"

echo "[APUF CACHE] Initializing isolated Lake workspace: $CACHE"
(
  cd "$CACHE"
  lake update
  lake exe cache get
)

test -d "$CACHE/.lake/packages/mathlib"
test -f "$CACHE/lake-manifest.json"
echo "[APUF CACHE] Initialization complete."
