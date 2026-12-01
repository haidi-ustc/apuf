#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
PES_ROOT="$(cd "$PROJECT/.." && pwd)"
ENV="$PES_ROOT/.venv-apuf-bench"
INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"

if [ ! -x "$ENV/bin/python" ]; then
  echo "[SETUP] Creating the shared MatterSim/CHGNet comparison environment first."
  bash "$HERE/setup_apuf_benchmark_env.sh"
fi

source "$ENV/bin/activate"
echo "[SETUP] Installing CHGNet 0.3.0 into $ENV (reuse the existing PyTorch/CUDA build)."
python -m pip install "chgnet==0.3.0" -i "$INDEX"
python -m pip check

python - <<'PY'
import torch, ase, pymatgen, chgnet
print("torch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("ASE:", ase.__version__)
print("CHGNet:", getattr(chgnet, "__version__", "unknown"))
PY
echo "[SETUP] CHGNet comparison environment ready: $ENV"
