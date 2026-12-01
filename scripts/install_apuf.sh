#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$HERE/VERSION" ]; then
  PROJECT="$HERE"
elif [ -f "$HERE/../VERSION" ]; then
  PROJECT="$(cd "$HERE/.." && pwd)"
else
  echo "[ERROR] Cannot locate APUF-Lite project VERSION next to script: $HERE" >&2
  exit 2
fi
PES_ROOT="$(cd "$PROJECT/.." && pwd)"
ENV="$PES_ROOT/.venv"
INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
MODE="${1:-keep}"

echo "[INSTALL] APUF project=$PROJECT"
echo "[INSTALL] shared environment=$ENV"
if [ ! -x "$ENV/bin/python" ]; then
  bash "$PES_ROOT/setup_env.sh"
fi
PY="$ENV/bin/python"

if [ "$MODE" = "cuda" ]; then
  echo "[INSTALL] Installing PyTorch 2.4.1 CUDA 12.4 (compatible with NVIDIA driver 555.42.06+)"
  "$PY" -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu124
elif [ "$MODE" != "keep" ]; then
  echo "Usage: bash install_apuf.sh [keep|cuda]" >&2
  exit 2
else
  echo "[INSTALL] Keeping existing PyTorch build unchanged."
fi

echo "[INSTALL] Installing ASE, NumPy and tqdm from Tsinghua mirror."
"$PY" -m pip install ase 'numpy<2' tqdm -i "$INDEX"
"$PY" -m pip check

echo "[INSTALL] Runtime check:"
"$PY" - <<'PY'
import torch, ase, numpy, tqdm
print("torch:", torch.__version__)
print("torch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
print("ASE:", ase.__version__)
print("NumPy:", numpy.__version__)
print("tqdm:", tqdm.__version__)
PY
echo "[INSTALL] Complete."
