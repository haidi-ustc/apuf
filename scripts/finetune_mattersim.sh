#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$HERE/VERSION" ]; then
  PROJECT="$HERE"
  PES_ROOT="$(cd "$HERE/.." && pwd)"
else
  PES_ROOT="$HERE"
  PROJECT=""
  for d in "$PES_ROOT"/APUF-Lite-v*/; do
    if [ -f "$d/VERSION" ]; then PROJECT="$(cd "$d" && pwd)"; break; fi
  done
  [ -n "$PROJECT" ] || { echo "Cannot locate an APUF-Lite-v* project next to this script." >&2; exit 2; }
fi
ENV="$PES_ROOT/.venv-apuf-bench"
SRC="$PROJECT/references/mattersim-source"
if [ ! -f "$SRC/pyproject.toml" ]; then
  echo "[ERROR] MatterSim source not found at $SRC. Run scripts/setup_apuf_benchmark_env.sh first" >&2
  echo "        (it needs references/mattersim-source.tar.gz, which this release does not bundle)." >&2
  exit 3
fi
DATA_DIR="${1:-$PROJECT/data/auto_split}"
OUT="$PROJECT/results/mattersim_finetune"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-0.0002}"
DEVICE="${DEVICE:-cuda}"
MODEL="${MODEL:-mattersim-v1.0.0-1m}"
NPROC="${NPROC:-1}"

if [ ! -x "$ENV/bin/python" ]; then
  echo "[ERROR] MatterSim environment missing. Run: bash $PES_ROOT/setup_apuf_benchmark_env.sh" >&2
  exit 2
fi
if [ ! -f "$DATA_DIR/train.extxyz" ] || [ ! -f "$DATA_DIR/valid.extxyz" ]; then
  echo "[ERROR] Train/valid splits missing. Run tools/prepare_dataset.py first." >&2
  exit 3
fi
source "$ENV/bin/activate"
mkdir -p "$OUT"
python "$PROJECT/tools/patch_mattersim_source.py" --source "$SRC"
cd "$SRC"

LOG="$OUT/finetune.log"
META="$OUT/timing.json"
START_EPOCH="$(date +%s)"
START_ISO="$(date -Is)"
echo "[MATTERSIM] started=$START_ISO" | tee "$LOG"
echo "[MATTERSIM] device=$DEVICE epochs=$EPOCHS batch_size=$BATCH_SIZE lr=$LR nproc=$NPROC" | tee -a "$LOG"
echo "[MATTERSIM] train=$DATA_DIR/train.extxyz valid=$DATA_DIR/valid.extxyz" | tee -a "$LOG"
export PYTHONUNBUFFERED=1

set +e
torchrun --standalone --nproc_per_node="$NPROC" \
  src/mattersim/training/finetune_mattersim.py \
  --load_model_path "$MODEL" \
  --train_data_path "$DATA_DIR/train.extxyz" \
  --valid_data_path "$DATA_DIR/valid.extxyz" \
  --save_path "$OUT" \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --include_forces \
  --include_stresses \
  --save_checkpoint 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e

END_EPOCH="$(date +%s)"
END_ISO="$(date -Is)"
ELAPSED=$((END_EPOCH-START_EPOCH))
"$ENV/bin/python" - "$META" "$START_ISO" "$END_ISO" "$ELAPSED" "$STATUS" "$EPOCHS" "$BATCH_SIZE" "$DEVICE" <<'PY'
import json,sys
p,start,end,elapsed,status,epochs,batch,device=sys.argv[1:]
json.dump({"started":start,"finished":end,"elapsed_seconds":int(elapsed),
           "elapsed_hms":f"{int(elapsed)//3600:02d}:{(int(elapsed)%3600)//60:02d}:{int(elapsed)%60:02d}",
           "exit_code":int(status),"epochs_requested":int(epochs),
           "batch_size":int(batch),"device":device},open(p,"w"),indent=2)
PY
echo "[MATTERSIM] finished=$END_ISO elapsed=${ELAPSED}s exit=$STATUS" | tee -a "$LOG"
echo "[MATTERSIM] log=$LOG timing=$META" | tee -a "$LOG"
if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
echo "[MATTERSIM] checkpoint=$OUT/best_model.pth"
