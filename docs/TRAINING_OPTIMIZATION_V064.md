# APUF-Lite V0.6.4 — training stability and throughput

## 1. Data shuffle and coverage

Training indices are deterministically shuffled using the run seed. When an
epoch uses a subset (for example 1500 of 6008 structures), a cycle sampler
draws without replacement across epoch boundaries. Thus four epochs of 1500
samples cover all 6008 training structures once, apart from the small wrap
boundary; the selected subset is shuffled before batching.

This is distinct from train/validation/test splitting. For trajectory data
with repeated composition, `split-method auto` keeps the chronological holdout
to reduce leakage between nearby frames. Only the training split is shuffled.
Use random splitting only when structures are independent samples.

## 2. Batch size

V0.6.4 defaults to effective batch size 32, not 128. With 1500 selected
structures this gives about 47 optimizer updates per epoch instead of 12.
The implementation is gradient accumulation, not true vectorized graph
batching: structures are still processed one by one to support variable atom
counts and avoid holding multiple force-derivative graphs simultaneously.

## 3. Stress sampling

One stress-labelled structure per optimizer batch is selected by default.
Energy and force losses are computed for every structure. The sampled stress
loss estimates the batch-average stress objective and is not divided by the
number of structures a second time. Validation still evaluates stress for
every validation structure with a stress label.

Use `--stress-per-batch 2` to increase stress supervision or `0` to disable
stress training. Do not compare runs without recording this setting.

## 4. Learning-rate and checkpoint stability

AdamW starts at 5e-4. ReduceLROnPlateau halves the learning rate after three
non-improving validation-score epochs, down to 5e-5. The score is the mean of
normalized energy, force and stress MAEs, using fixed scales (0.1 eV/atom,
0.1 eV/A and 0.02 eV/A^3 by default). The best checkpoint is selected by this
single score, rather than choosing different epochs for different tasks.

## 5. Throughput optimizations

- ASE structures and labels are converted to tensors once before training.
- Periodic integer image shifts are precomputed once per structure. This
  removes per-forward cell SVD and associated host/device synchronization.
- Validation error sums are accumulated on the selected device and copied
  back only once per split, avoiding per-structure CUDA synchronization.
- CUDA peak allocated and reserved memory, device name and build are logged.

## 6. Usage

```bash
python -u train_apuf.py \
  --data data/source.extxyz \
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

Use `--batch-size 64` if training remains stable. Avoid 128 initially:
with 1500 structures it gives only about 12 optimizer updates per epoch.
For full coverage each epoch, use `--max-steps-per-epoch 0`.

## 7. Important scientific checks

- Keep the same split manifest and seed for comparisons.
- Compare both sequential trajectory holdout and independent random holdout
  when appropriate; do not use random split to leak adjacent MD frames.
- Monitor energy, force and stress separately in addition to the normalized
  checkpoint score.
- Confirm GPU use from the startup device/GPU line and `nvidia-smi`; small
  peak memory alone does not prove CPU execution or CUDA failure.
- This remains gradient accumulation, not true multi-structure GPU batching.


## 8. Elemental reference-energy initialization

Before optimization, V0.6.4 solves a small least-squares composition model:

`E_ref(structure) ~= sum_Z n_Z * mu_Z`

The fitted per-element references initialize a trainable atomic-energy offset
in the scalar energy model. This removes much of the large composition/energy
baseline that an uninitialized neural readout would otherwise need to learn.
The model still learns residual environment-dependent energy. This is a
standard linear baseline, not a claim that energies are purely compositional.
For single-element Li data it initializes the Li reference directly; for
multi-element data it fits the present species jointly.
