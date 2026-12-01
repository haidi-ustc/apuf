#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v lean >/dev/null || { echo "Lean 4 is required."; exit 2; }
command -v lake >/dev/null || { echo "Lake is required."; exit 2; }
echo "[1/2] Resolve pinned Mathlib once"
lake update
echo "[2/2] Populate Mathlib cache once"
lake exe cache get
echo "Running the single OneKey verification script..."
bash "$(dirname "$0")/../onekey_test.sh"
