# APUF V0.6.2 training progress and runtime

## Why the previous run was slow

The observed split contains 6008 train, 751 validation and 750 test structures.
The old loop ran 6008 sequential optimization steps per epoch. Each step
computed an energy, a coordinate gradient for forces, and a strain derivative
for stress, followed by backpropagation through those derivatives. This is
substantially more expensive than a forward-only energy model.

## V0.6.2 iteration profile

Defaults:
- maximum 1500 randomly selected training structures per epoch;
- force supervision on every selected structure;
- stress derivative/loss every 4 selected structures;
- sampled stress loss is multiplied by 4 to preserve its expected average
  contribution;
- tqdm progress bar shows ETA and current loss components;
- validation still evaluates all validation structures and all available
  observables;
- best validation checkpoint is saved each time validation improves.

This cuts the nominal training updates per epoch from 6008 to at most 1500
(about 4x fewer updates), and reduces stress derivative evaluations by about
4x. It does not imply a guaranteed 16x wall-time speedup because force
higher-order derivatives, validation and kernel overhead remain.

## Full-fidelity run

```bash
python -u train_apuf.py \
  --data data/source.extxyz \
  --epochs 50 \
  --max-steps-per-epoch 0 \
  --stress-every 1 \
  --device cuda \
  --out results/apuf_full.pt \
  2>&1 | tee results/training_full.log
```

## Fast iteration run

```bash
python -u train_apuf.py \
  --data data/source.extxyz \
  --epochs 30 \
  --max-steps-per-epoch 1500 \
  --stress-every 4 \
  --patience 8 \
  --device cuda \
  --out results/apuf_fast.pt \
  2>&1 | tee results/training_fast.log
```

## Timing artifacts

- `*.training.jsonl`: per-epoch machine-readable metrics and durations;
- `*.training.csv`: spreadsheet-friendly per-epoch metrics;
- `training_timing.json`: start/end, training/total elapsed time, mean epoch,
  mean train-step time, ETA estimate, best epoch and test metrics;
- console log: live progress and ETA.

MatterSim fine-tuning writes `results/mattersim_finetune/finetune.log` and
`timing.json`. These report wall time for the entire MatterSim fine-tune
process. Per-epoch logs are emitted by MatterSim's own logger.
