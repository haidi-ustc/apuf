# APUF V0.6.3 — epoch-level logging and effective batching

## Changes from V0.6.2

1. Removed tqdm and per-structure progress output from the APUF training loop.
2. Exactly one structured JSON record is printed at the end of each epoch.
3. Added `--batch-size`, default 4.
4. Uses gradient accumulation: per-structure backward passes accumulate into
   one optimizer update per batch. This handles variable atom counts and
   limits peak autograd memory compared with retaining multiple graphs.
5. Training summary records effective batch size and optimizer updates/epoch.

## What this does and does not accelerate

For 1500 selected structures per epoch:
- batch size 1: 1500 optimizer updates;
- batch size 4: 375 optimizer updates;
- batch size 8: 188 optimizer updates (last batch may be smaller).

Forward and force-gradient computation still occurs once per structure.
Therefore the main expected gain is fewer optimizer updates and cleaner output,
not a guaranteed 4x throughput improvement. True vectorized GPU batching
requires padded/ragged neighbor batching and is a separate optimization.

## Usage

```bash
python -u train_apuf.py \
  --data examples/Li.xyz \
  --epochs 30 \
  --max-steps-per-epoch 1500 \
  --batch-size 4 \
  --stress-every 4 \
  --device cuda \
  --out results/apuf_invariant.pt \
  2>&1 | tee results/training_console.log
```

Set `--batch-size 8` to increase the effective batch. Use `--batch-size 1`
to reproduce the prior optimizer-update frequency.
