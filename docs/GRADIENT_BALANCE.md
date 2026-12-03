# Gradient balance and clipping diagnostics (stage v0.7.3, plan v2 step 0c)

Two observational instruments, neither of which changes training:

1. `tools/diagnose_v071.py grad-balance` decomposes the training gradient of a frozen checkpoint
   into its energy, force and stress terms on a fixed panel of training batches.
2. `train_apuf.py --clip-stats on` (the default) logs per-epoch clipping statistics.

## 1. Gradient-balance probe

### Objective decomposition

For a batch b of B frames with stress set S_b, the trainer's objective is
(`train_apuf.training_sample_loss`):

L_b = Σ_i (λ_E·le_i + λ_F·lf_i)/B + Σ_{i∈S_b} λ_S·ls_i / max(1, |S_b|)

- le_i = (E/N − E_ref/N)² in (eV/atom)².
- lf_i = mean of squared force residuals in (eV/Å)².
- ls_i = mean of squared stress residuals over nine entries, in GPa² when `--stress-loss-unit GPa`.
- S_b is the first `--stress-per-batch` stress-labelled frames of the batch, chosen the same way as in the trainer.

The probe computes three separate parameter gradients with `torch.autograd.grad`:
- g_E = ∇Σλ_E·le_i/B
- g_F = ∇Σλ_F·lf_i/B
- g_S = ∇Σλ_S·ls_i/max(1,|S_b|)

It also computes the gradient of the whole objective. g_E + g_F + g_S must equal that total. The
residual is reported per batch as `decomposition_residual_norm`. `norm_total_pre_clip` is the
norm that `clip_grad_norm_` would receive.

### Panel

`random.Random(panel_seed).sample(range(train_frames), batches*batch)` gives the frames, with no
repeats. Consecutive slices of `batch` frames form the batches. The JSON stores the indices of
every batch. Only `train.extxyz` is opened, and the checkpoint is read-only: its SHA-256 is
recorded and checked again before the report is written.

Graph: sparse, builder `ase`, requested skin 0.5 Å, guarded by the trainer's precision rule.
This is the same choice as the frozen evaluator.

### Reported quantities

| field | meaning |
|---|---|
| `norm_E`, `norm_F`, `norm_S` | L2 norm over all parameters of each weighted term's gradient |
| `norm_total_pre_clip` | norm of the whole objective's gradient |
| `cos_EF`, `cos_ES`, `cos_FS` | pairwise cosines (null if either vector is zero) |
| `ratio_F_over_S`, `ratio_F_over_E` | norm ratios per batch |
| `clip_multiplier` | min(1, clip/(norm_total + 1e-6)), the factor `clip_grad_norm_` applies |
| `summary.implied_stress_weight_equal_FS_norm` | λ_S · median_b(‖g_F,b‖/‖g_S,b‖) |
| `summary.clip_fraction` | fraction of panel batches with multiplier < 1 |

g_S is linear in λ_S, so the implied weight is the stress weight that would make the median force
and stress gradient norms equal at the probed checkpoint. Batches with no stress frame are left
out of the median. Plan v2 runs A3 at this value rounded to two significant figures, and only if it
is below 0.1.

The gradient norms are in units of the weighted objective per parameter unit. Ratios and cosines
are dimensionless.

### Command (plan v2 step 0c)

```
python tools/diagnose_v071.py grad-balance --ckpt "$R42" --split-dir "$S" \
  --panel-seed 0 --batches 32 --batch 8 --stress-per-batch 8 \
  --lambda-energy 1.0 --lambda-force 1.0 --lambda-stress 0.1 --stress-loss-unit GPa \
  --clip 1.0 --device cuda --json-out "$O/step0/grad.json"
```

The run is capped at 15 minutes; if it takes longer, stop and report. Plan v2 runs the clip-3.0
run (K3) only if `summary.clip_fraction` ≥ 0.5.

**Caveat.** The probe measures the final checkpoint, not the run as it trained. Clipping frequency
during training comes from the trainer statistics below. Runs from before v0.7.3 do not have them.

## 2. Trainer clip statistics

The trainer adds the following to every epoch record (JSONL and CSV; CSV columns are fixed by the
first epoch):

- `grad_clip_value`, `grad_norm_updates`
- `grad_clip_fraction`: fraction of optimizer updates whose applied multiplier was below one;
  `null` when `--grad-clip 0`
- `grad_norm_pre_clip_p50`, `_p90`, `_p99`, `_max`: quantiles of the norms returned by
  `clip_grad_norm_`, which are pre-clip
- `clip_multiplier_p50`, `_p90`, `_p99`, `_min`: quantiles of min(1, clip/(norm + 1e-6))

Quantiles use linear interpolation, as `numpy.percentile` does. The values are computed after the
epoch's last `opt.step()` from norms the trainer already keeps for `mean_gradient_norm`, so they
consume no randomness and feed nothing back into training. `tests/test_clip_stats.py` runs the
trainer twice, with the statistics on and off, and requires bit-identical losses, validation
metrics, learning rates and saved weights.

`--clip-stats off` restores the v0.7.2 record layout. The `[TRAIN]` header line reports
`grad_clip=… clip_stats=…` and lists the added fields.
