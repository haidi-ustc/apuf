# APUF-Lite v0.6.4

## OneKey

```bash
cd ~/dev/pes/APUF-Lite-v0.6.4
bash onekey_test.sh
```

## Recommended training command

```bash
source ~/dev/pes/.venv/bin/activate
cd ~/dev/pes/APUF-Lite-v0.6.4

python -u train_apuf.py \
  --data examples/Li.xyz \
  --split-dir data/auto_split \
  --epochs 40 \
  --max-steps-per-epoch 1500 \
  --batch-size 32 \
  --stress-per-batch 1 \
  --lr 5e-4 \
  --device cuda \
  --seed 42 \
  --out results/apuf_v064.pt \
  2>&1 | tee results/training_v064.log
```

### Main changes

- Deterministic shuffled-cycle sampling without replacement until all train
  structures have been visited.
- Effective batch default 32 (gradient accumulation), giving about 47
  optimizer updates per 1500-structure epoch.
- One stress-labelled structure per optimizer batch by default.
- AdamW + ReduceLROnPlateau; normalized multi-task validation score selects
  one best checkpoint.
- Tensor/label caching and precomputed periodic image shifts.
- Device, CUDA build, GPU name, peak allocated/reserved memory, epoch time,
  validation time and throughput in logs.

For full data coverage in every epoch use `--max-steps-per-epoch 0`.
For stronger stress supervision use `--stress-per-batch 2`.
This version still processes structures sequentially; it is not true
vectorized multi-structure GPU batching.
