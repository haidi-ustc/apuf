# Stage v0.7.3 plan — close the force/stress gap to MatterSim by fixing underfitting

Target, on `results/s19/grouped` and each metric divided by its own constant baseline: force ≤ 13.1 %,
stress ≤ 4.83 %, energy ≤ 6.75 %, with params ≤ 88 661 (80 601 + 10 %) and the matched harness.
Goals 1 and 2 hold: one scalar energy, no force or stress head, invariant features only.

## 0. Code facts the plan depends on (from reading the code at 5a64168; the driver should confirm them)
- F1. `train_apuf.py:495` already has `ReduceLROnPlateau` on the valid score (patience 3, factor 0.5,
  min 5e-5). The LR was still 5e-4 at epoch 40. So the valid score set a new best at least every 3
  epochs right to the end: **the run was still converging when it stopped.**
- F2. The harness passes `--stress-per-batch <batch_size>` (8), so stress is supervised on all 8
  structures per update, not 1. The driver should confirm this from the `stress_per_batch=` line in
  `apuf/train.log`.
- F3. Budget: 1 500 structures/epoch × 40 = 60 000 structures, about 10 passes over 6 007 frames and
  7 500 updates.
- F4. The harness does not forward `--angular-species-rank`, `--cutoff`, or an APUF-only λ. Ablations
  therefore call `train_apuf.py` directly with the harness's exact arguments, and only the final
  configuration goes through the harness (after a pass-through flag is added, in the implementation turn).
- F5. Checkpoint selection score = mean(E/0.1, F/0.1, S/0.02) on valid. This score is dominated by force,
  which is the selection we want.

## 1. Ranked hypotheses for underfitting (train-normalised force 22.1 % ≈ test 21.7 %)
| # | hypothesis | supporting observation | falsified if (train-normalised force, vs R0 noise band) |
|---|---|---|---|
| H1 (d) | under-training / optimisation | F1 (LR never decayed), F3 (only ~10 passes), mean grad-norm 1.88 > clip 1.0 (if that is the pre-clip norm, a typical step is clipped) | A1 (2× epochs) is inside the noise band AND the per-epoch valid-force curve over epochs 30–40 of R0 is flat |
| H2 (a) | stress term dominates the gradient | 83 % of the weighted loss; F and S are coupled derivatives of one E | A3 (λ_S 0.01) is inside the noise band |
| H3 (b) | angular species resolution too coarse | error is lowest at the coordination peak, rises off-peak and in expanded cells, and rises with fingerprint distance | C1 (asr 8) is inside the noise band |
| H4 (c) | rank-8 bottleneck into hidden 64 | compact low-rank design; rank sets the many-body expressivity | B2 (rank 16) is inside the noise band |
| H5 (e) | not enough capacity in absolute terms | — (open question) | B1 (24 893 params) reaches ≈22 % → capacity is not binding. If B1 is much worse and B3 much better → it is capacity-bound, and at parity the answer has to be representation efficiency, not size |

I rank H1 first because F1 is direct evidence that the run was cut off while still improving. H2 comes
second because it costs nothing in parameters. H3 is third because it is the only in-parity architectural
lever with an environment-level signature.

## 2. Single-variable ablation matrix (all seed 42 unless stated; Δ against R0)
Cost is in units of T0 = R0 `training_wall_seconds` on the s19 grouped split. **T0 has not been measured
on s19**: the committed `results/three_model_common_v072` (older split) recorded 450 s. Run M0 first.
| id | change | params | discriminates | parity | cost |
|---|---|---:|---|---|---|
| M0 | none — re-run R0 + train-fit eval | 80 601 | measures T0 and checks reproducibility | yes | 1 T0 + eval |
| R0s | R0 at seeds 43, 44 | 80 601 | seed noise band σ (needed for every verdict) | yes | 2 T0 |
| A1 | `--epochs 80` | 80 601 | H1 (update/pass count) | yes, but budget ×2 → see §5 | 2 T0 |
| A2 | `--lr 1e-3` | 80 601 | H1 (step size, given clipping) | yes | 1 T0 |
| A3 | `--lambda-stress 0.01` | 80 601 | H2 | **diagnostic** (breaks the matched loss) | 1 T0 |
| B1 | hidden 32, rank 4 | 24 893 | H5 | diagnostic | ≤1 T0 |
| B2 | rank 16 | 145 041 | H4 | **diagnostic** (+80 %) | measure |
| B3 | hidden 96, rank 16 | 218 193 | H5 upper bound | **diagnostic** (+171 %) | measure |
| C1 | `--angular-species-rank 8` | 82 981 | H3 | yes (+3.0 %) | ~1 T0 |
| C2 | `--radial-channels 8` | 88 357 | radial resolution (control for C1) | edge (+9.6 %) | ~1 T0 |
Order: M0 → R0s → A1, A3, B1 (the three that decide the branch) → C1, A2 → B2, B3, C2.
Decision tree: if A1 wins, the next run is a properly scheduled longer budget (and MatterSim gets the
same budget). If A3 wins, the fix has to keep λ_S matched across models, i.e. a re-run of all three at
the new λ_S. Changing APUF alone is not allowed in the fair table. If only C1 wins, adopt asr 8. If only
B2 or B3 win, write a parity-bounded rank/hidden trade (needs param counts measured by construction first).
Stacking: add winners one at a time (D1 = best, D2 = D1 + next), each its own run.

## 3. Acceptance criteria
- For every run, report: train-normalised and valid-normalised E/F/S (each divided by its own split's
  constant baseline), best_epoch, final LR, parameter count, and `training_wall_seconds`. Test is
  **never** loaded during ablation: `--test` points at train.extxyz, so `test_metrics` = train fit.
- Selection: valid-normalised force primarily, with the F5 score as the tie-break. A run counts as
  "better" only if Δ valid-normalised force < −max(2σ_seed, 1 pp), valid energy does not get worse by
  more than 2σ, and valid stress does not get worse by more than 2σ.
- Underfitting is fixed only if train-normalised force also drops. A valid gain without a train gain is
  noise or selection luck.
- Final candidate: 3 seeds must meet the criterion on valid before any test run. After that, run the
  harness test evaluation **once** (APUF, plus MatterSim if the budget changed). The test number is reported
  as-is, with no further tuning.

## 4. Commands on the GPU host (driver confirms the split file names)
```
S=results/s19/grouped; O=results/s20
BASE="--train $S/train.extxyz --valid $S/valid.extxyz --test $S/train.extxyz --epochs 40 \
 --max-steps-per-epoch 1500 --lr 5e-4 --batch-size 8 --seed 42 --device cuda --hidden 64 --rank 8 \
 --radial-channels 4 --angular-species-rank 4 --lambda-energy 1.0 --lambda-force 1.0 --lambda-stress 0.1 \
 --stress-loss-unit GPa --stress-per-batch 8 --grad-clip 1.0 --tf32 off --neighbor-backend sparse \
 --neighbor-skin 0.5"
python train_apuf.py $BASE --out $O/M0/apuf.pt                       # later flags override BASE
python train_apuf.py $BASE --seed 43 --out $O/R0s43/apuf.pt  # and 44
python train_apuf.py $BASE --epochs 80 --out $O/A1/apuf.pt
python train_apuf.py $BASE --lambda-stress 0.01 --out $O/A3/apuf.pt
python train_apuf.py $BASE --hidden 32 --rank 4 --out $O/B1/apuf.pt
python train_apuf.py $BASE --angular-species-rank 8 --out $O/C1/apuf.pt
python train_apuf.py $BASE --lr 1e-3 --out $O/A2/apuf.pt
python train_apuf.py $BASE --rank 16 --out $O/B2/apuf.pt
python train_apuf.py $BASE --hidden 96 --rank 16 --out $O/B3/apuf.pt
python train_apuf.py $BASE --radial-channels 8 --out $O/C2/apuf.pt
```
Each run writes `training_timing.json` next to `--out`, and its per-epoch valid metrics and LR go to the
log. Two items to measure once and send back: (i) the existing R0 `train.log`, specifically the per-epoch
valid force and LR for epochs 30–40; (ii) the valid-split constant baselines, from
`python tools/evaluate.py --split-dir $S --baseline <constant choice> --json $O/baselines.json`
(take the choice name from `--help`).
Final (after the pass-through flag is added): `python benchmarks/compare_three_models.py --train ... --valid
... --test $S/test.extxyz --epochs <E> --max-steps-per-epoch 1500 --batch-size 8 --seed <s> --skip-chgnet
[--skip-mattersim only if the budget is unchanged] --out-dir results/s20/final_seed<s>`.

## 5. Risks and minimum evidence
- Single seed: no verdict comes from seed 42 alone. The minimum is the R0s noise band plus 3 seeds for the
  final candidate.
- Budget mismatch: A1 or any longer schedule gives APUF more compute. If adopted, MatterSim must be re-run
  at the identical epochs/steps, and both wall-clock times must be reported. Otherwise the force comparison
  is not fair.
- λ mismatch: A3 is a diagnostic only. A changed λ_S goes into the fair table only if all three models
  are re-run with it.
- GPU sharing: wall-clock is valid only on an otherwise-idle GPU (record `nvidia-smi` before and after).
  Accuracy is unaffected, but the T0 units are not.
- Param creep: C2 sits at the +10 % edge, and B2/B3 are diagnostics only. Count params by construction
  before any stacked run.
- Selection leakage: the test split is read exactly once per final seed. Any re-run after looking at test
  is labelled post-hoc.
- Calling something an improvement requires all of: a train-fit gain, a valid gain larger than
  max(2σ, 1 pp) in 3/3 seeds, energy no worse, and parity with an equal budget.
