#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$HERE/VERSION" ] && [ -d "$HERE/references" ]; then
  PROJECT="$HERE"
  PES_ROOT="$(cd "$HERE/.." && pwd)"
else
  PES_ROOT="$HERE"
  PROJECT="$PES_ROOT/APUF-Lite-v0.6.4"
fi
ENV="$PES_ROOT/.venv-apuf-bench"
SRC="$PROJECT/references/mattersim-source"

mkdir -p "$SRC"
if [ ! -f "$SRC/pyproject.toml" ]; then
  tar -xzf "$PROJECT/references/mattersim-source.tar.gz" --strip-components=1 -C "$SRC"
fi

python3 "$PROJECT/tools/patch_mattersim_source.py" --source "$SRC"

if [ ! -x "$ENV/bin/python" ]; then
  python3 -m venv "$ENV"
fi
source "$ENV/bin/activate"
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# MatterSim's supplied pyproject requires torch >=2.2,<2.5.
# cu124 is compatible with the user's Linux driver 555.42.06 (CUDA 12.5).
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install -e "$SRC" -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "Isolated comparison environment ready: $ENV"
python - <<'PY'
import torch
print("torch",torch.__version__)
print("torch CUDA",torch.version.cuda)
print("CUDA available",torch.cuda.is_available())
if torch.cuda.is_available(): print("GPU",torch.cuda.get_device_name(0))
PY
