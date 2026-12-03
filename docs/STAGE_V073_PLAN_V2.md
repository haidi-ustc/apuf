# Stage v0.7.3 plan v2 — force/stress gap on grouped elemental Li (replaces v1 `STAGE_V073_FORCE_UNDERFIT_PLAN.md`)

## 1. Findings adjudication
| # | verdict | reason (code read at 5a64168 or driver confirmation) |
|---|---|---|
| 1 | ACCEPT | v1 F1 was wrong (driver item 4). The JSONL row's LR is written *after* `scheduler.step` (`train_apuf.py:594-605`), so it is the LR of the next epoch. Epochs 31–36 therefore trained at about 1.3e-4, epochs 37–40 at 6.3e-5, and the 5e-5 floor would only have applied from epoch 41. The schedule did decay, so H1 loses its top rank. Codex's arithmetic checks out: 1−13.1/21.7 = 39.6 %; 0.031420→0.030574 = −2.69 %; 1−0.9731⁴ = 10.3 %. A fresh 80-epoch run is deferred. Restarting from `apuf.pt` is not an extension of the run: the saved dict at `:621-628` holds `state_dict`, config and history, but no optimizer, scheduler or sampler state. |
| 2 | ACCEPT | Mechanism confirmed by the driver (item 2, `apuf_invariant.py:218`). On a one-element set the species-conditioned angular gate collapses to a free bias per shell, so C1 is dropped. §2 states the consequence for H3 as a whole. |
| 3 | ACCEPT | Per-sample losses are as codex describes (`train_apuf.py:225-249`; stress `ls/max(1,stress_n)`). The loss share says nothing about gradient share, so A3's weight is calibrated from measured gradients (§3). Adopting A3 means `--common-stress-weight` for all three models, CHGNet included. |
| 4 | ACCEPT | `clip_grad_norm_` returns the pre-clip norm (`:560`), so the logged 1.88 mean says nothing about how often clipping happens (driver item 3). Frequency is measured first, and the clip run is conditional on it. |
| 5 | PARTIAL | Accepted: a first screen of 2 fits plus 1 conditional fit, M0 cut, and A1/A2/B1–B3/C1/stacking deferred. Changed: R0 at seeds 43/44 already exists (driver item 5), so confirmation costs 110 min instead of 220. |
| 6 | ACCEPT | Verified: the checkpoint is saved on the first strict minimum of the F5 score (`if score<best`, `:618`). `tools/evaluate.py:352-356` builds paths and hashes for train, valid **and test**. `diagnose_v071.py eval-ckpt` scores only the named `--split`s, with the same reductions as `train_apuf.evaluate` (`:299-308`, 9-entry stress). The 0.216 vs 0.00009 epoch-30→31 deltas come from s19 JSONL that is not in this checkout. I accept them as reported, and the mechanism holds regardless. |
| 7 | ACCEPT | Treated as a hard requirement (driver item 6). §5 has separate advancement and closure rules, and closure is fixed at F ≤ 13.1 %, so it cannot pass at 20 %. |
| 8 | ACCEPT, extended | Developer addition: **on elemental Li, parameter parity is nominal**. Per-species tables (`element`, `atomic_energy`, `neighbor_basis`, `low_rank` 119×64×8 = 60 928, `angular_coeff`, both angular species tables) hold 72 471 of the 80 601 parameters. Only the Li row is trained: 609 parameters. Shared readouts hold 8 130. **About 8 739 parameters are active.** The same accounting reproduces every count in the brief: 80 601; C2 88 357; rank 9 88 656; B1 24 893. Every run reports total **and** active counts. |

## 2. Revised hypotheses — what each remaining experiment can and cannot decide
- **H-S, stress dominates the gradient (was a).**
  - *Probe P1:* weighted pre-clip gradient norms ‖g_E‖, ‖g_F‖, ‖g_S‖ and their pairwise cosines on a fixed training panel.
  - *Run A3* at the calibrated λ*.
  - Can decide: whether lowering the stress weight improves force at a fixed recipe.
  - Cannot decide: a null A3 does not falsify H-S on its own. Large, opposing g_S in P1 plus a null A3 means "competition exists but is not what binds".
- **H-K, clipping limits optimisation (new, from finding 4).**
  - *Probe P1* clip statistics, then *run K3* (`--grad-clip 3.0`).
  - Can decide: whether the clip throttles fitting under this recipe.
  - Cannot decide: anything about the effect of total epochs.
- **H-R, shell resolution / active capacity (b and c reframed).**
  - *Run C2* (`--radial-channels 8`): radial shells go 4→8, the Gram input goes 32→128, and active parameters go about 8.7k→14.1k (+62 %).
  - Cannot decide: whether resolution or active capacity is responsible. A win is reported as "finer shells + more active capacity".
  - Separating them needs rank 9 (+385 active) or a shell-count change at fixed readout width. Both are deferred to the next stage if C2 wins.
- **H-A, angular species resolution (b, original form).**
  - Not testable on this dataset. The only angular-resolution levers left on Li are (i) the shell count feeding the Gram matrices, which C2 covers, and (ii) angular order: the model stops at the dipole plus traceless quadrupole, ℓ ≤ 2.
  - ℓ = 3 needs new code and a new Lean statement, so it is deferred.
  - Also: on Li the `radial_species` features are multiples of the scalar shell densities, so they are redundant.
- **H-T, training length (d).** Deferred (finding 1). If it becomes decisive, use one 80-epoch trajectory and compare its epoch-40 and epoch-80 F5 checkpoints under the same rule.
- **H-C, absolute capacity (e).** Deferred. B1 changes width and rank together and has about 2.6k active parameters, so it cannot isolate a cause. A capacity test on Li needs active-parameter accounting first, which is in the §5 package. Neither outcome here supports a claim that the model class has an error floor.

## 3. Run matrix, in order
Times use T0 = 55 min (codex's figure). Step 0a records the real `training_wall_seconds`.
Common variables:
```
S=results/s19/grouped; O=results/s20
R42=<checkpoint behind the published seed-42 row>
R43=results/s19/seeds/apuf-43/apuf/apuf.pt
R44=results/s19/seeds/apuf-44/apuf/apuf.pt
BASE="--train $S/train.extxyz --valid $S/valid.extxyz --epochs 40 --max-steps-per-epoch 1500 --lr 5e-4 \
 --batch-size 8 --seed 42 --device cuda --hidden 64 --rank 8 --radial-channels 4 --angular-species-rank 4 \
 --lambda-energy 1.0 --lambda-force 1.0 --lambda-stress 0.1 --stress-loss-unit GPa --stress-per-batch 8 \
 --grad-clip 1.0 --tf32 off --neighbor-backend sparse --neighbor-skin 0.5"
```
`--test` is never passed during screening; omitting it is allowed (`--test` defaults to None).

**Step 0 — no fits. Needs I1 and I3 from §6.**
- 0a. Provenance check.
  - `sha256sum $S/*.extxyz` must match the split manifest.
  - Record `best_epoch`, config and `training_wall_seconds` for R42/R43/R44 → `$O/step0/provenance.json`.
- 0b. Denominators and baseline scores on train and valid.
  - Denominators (train-mean energy per atom, zero force, zero stress): `python tools/constant_baseline.py --split-dir $S --split train --split valid --json $O/step0/denom.json`
  - For each of R42, R43, R44: `python tools/diagnose_v071.py eval-ckpt --ckpt $R --split-dir $S --split train --split valid --skins 0.5 --builders ase --device cuda --per-frame-out $O/step0/<seed>.npz --json-out $O/step0/<seed>.json`
  - From these, compute σ_F, σ_E, σ_S: the standard deviation over the 3 seeds of R0's normalised valid metrics.
- 0c. Gradient and clipping probe.
  - `python tools/diagnose_v071.py grad-balance --ckpt $R42 --split-dir $S --split train --panel-seed 0 --batches 32 --batch 8 --stress-per-batch 8 --lambda-stress 0.1 --device cuda --json-out $O/step0/grad.json`
  - Output: per batch ‖g_E‖, ‖g_F‖, ‖g_S‖ (weighted, pre-clip), pairwise cosines, total norm, clip multiplier min(1, 1/norm).
  - Summary: fraction of batches with norm > 1, norm quantiles p10/p50/p90/max, and λ* = 0.1·median_b(‖g_F,b‖/‖g_S,b‖) rounded to 2 significant figures.
  - Time cap 15 min; if exceeded, stop and report.

**Step 1 — screen (about 110 min, C2's real time recorded).**
- C2: `python train_apuf.py $BASE --radial-channels 8 --out $O/C2_s42/apuf.pt`
- A3: `python train_apuf.py $BASE --lambda-stress <λ*> --out $O/A3_s42/apuf.pt`
  - Run only if λ* < 0.1. If λ* ≥ 0.1, skip and record "H-S: stress gradient not dominant".
- Score each with the 0b `eval-ckpt` command on train and valid.

**Step 2 — conditional (0 or 55 min).**
- K3: `python train_apuf.py $BASE --grad-clip 3.0 --out $O/K3_s42/apuf.pt`
- Run only if the 0c clip fraction is ≥ 0.5.
- The combined A3+K3 run is not bought.

**Decision after steps 1–2.** Apply the advancement rule (§5) to each candidate against R42.
- None advances: stop. No test access. Write the bounded negative result (§5).
- One or more advances: the finalist is the one with the lowest valid-normalised force, with the F5 score as tie-break. Nothing is stacked.

**Step 3 — confirmation (about 110 min).**
- Finalist at `--seed 43` and `--seed 44`, `--out $O/<id>_s4{3,4}/apuf.pt`, scored with eval-ckpt as in 0b.
- Pairs (finalist, R0) are formed per seed. The confirmation rule (§5) must pass, otherwise stop before test.

**Step 4 — comparators (only if the finalist is A3).**
- Run three times, s ∈ {42, 43, 44}:
  `python benchmarks/compare_three_models.py --train $S/train.extxyz --valid $S/valid.extxyz --test $S/test.extxyz --epochs 40 --max-steps-per-epoch 1500 --batch-size 8 --seed <s> --common-stress-weight <λ*> --skip-apuf --out-dir $O/cmp_lam_s<s>`
- Cost: 3×(T_M + T_C), where T_M and T_C are read in step 0a from `results/s19/seeds/mattersim-43` and the s19 CHGNet record.
- For C2 or K3 no comparator re-run is needed:
  - C2 changes the architecture under the same loss and budget.
  - K3 changes an APUF-native optimiser setting, of the kind the harness already lets differ by framework (`compare_three_models.py:184`). This is disclosed.
  - The comparators are the existing s19 MatterSim/CHGNet seeds 42/43/44.

**Step 5 — terminal evaluation, run once.**
- One invocation per frozen checkpoint (finalist ×3 and R0 ×3), all on test:
  `eval-ckpt --split test --per-frame-out …`
- Test denominators: `constant_baseline.py --split test`.
- Group bootstrap: `python tools/group_bootstrap.py --per-frame $O/final/*.npz --groups $S/manifest.json --pairs seed --resamples 10000 --json-out $O/final/ci.json`

## 4. Evaluation discipline
- **Checkpoint identity.** Every fit keeps the trainer's native F5 epoch policy, R0 included. Train-fit, valid and test numbers for a run all come from **one** file; its sha256 is recorded in every JSON that cites it. No force-first re-selection inside a run is done this stage.
- **Scoring only the named splits.**
  - Screening and confirmation name `train` and `valid` only.
  - `tools/evaluate.py` and the harness's APUF path are not used before step 5, because both touch test.
  - Denominators come from the same frames as the numerators: energy MAE of the train-mean energy per atom, weighted per frame; mean |force component| pooled over all Cartesian components; mean |stress entry| over all 9 entries.
- **Sealing test.**
  - Before step 5, `$O` must contain no test-derived file.
  - Step 5 runs exactly once, after the finalist and all its seeds are frozen. Its outputs are reported unchanged.
  - Any later run is labelled post hoc.
  - The R0 seed-42 test number was already public, so it is used only as a comparator and never for selection.

## 5. Decision rules, closure, five-goal package
All ratios are normalised metrics on the stated split, kept unrounded.

**Advancement (seed 42, valid split).** A candidate advances only if all four hold:
- ΔF ≤ −max(3.0 pp, 2σ_F)
- ΔS ≤ 0
- ΔE ≤ +2σ_E
- the run finished without early-stop pathology

The 3 pp floor follows from the gap: closure needs −8.6 pp. A lever worth less than 3 pp would need three or more stacked levers, which this stage does not fund. The train-normalised ΔF is reported. A train gain supports the underfit explanation; a valid-only gain is labelled "generalisation", not "fit".

**Confirmation (seeds 43 and 44, valid split).** All three seed-paired ΔF ≤ −3.0 pp, and the seed-mean ΔS ≤ 0.

**Closure (test, step 5).** The same configuration's mean over seeds 42/43/44 must satisfy all three at once:
- E ≤ 6.75 %
- F ≤ 13.1 % (raw force ≈ 0.0186 eV/Å or less on the supplied scale)
- S ≤ 4.83 %

Per-seed values, the seed SD and the group-bootstrap 95 % CI are reported alongside. Force at 20 % fails closure by construction. If R0's own 3-seed energy mean is already above 6.75 %, the threshold still stands and the owner is told; it is not relaxed.

**Separate claims, never merged.**
- (i) "Below the seed-42 MatterSim numbers": this is closure.
- (ii) "Parity with MatterSim": needs the paired 3-seed MatterSim at the same loss, and the bootstrap CI upper bound of (APUF − MatterSim) ≤ +1.0 pp on F and on S.
- (iii) "Underfit reduced": needs the train-normalised ΔF ≤ −3 pp in 3 of 3 seeds.
- Partial success (advanced, not closed) is reported as an improvement of X pp, "gap not closed".

**Bounded negative.** The result states exactly which levers failed the 3 pp screen at seed 42: C2 at 88 357 total / about 14.1k active parameters; A3 at λ*; K3 if it ran. H-T, H-C and ℓ = 3 remain open.

**Five-goal package** (the finalist and R0, at the scope "grouped elemental Li"):
- **Goal 1.** Total and active parameter counts. Dimensions (hidden, rank, K, ℓ ≤ 2). Confirmation that the change adds no equivariant tensor path.
- **Goal 2.** The finalist's actual config run through the invariance, dense/sparse parity and finite-difference force/strain tests (I4), with an energy-only output head.
- **Goal 3.** `benchmark_apuf_invariant.py` (I5) run on the finalist and R0 configs on an idle RTX 4090 D-class GPU (`nvidia-smi` captured before and after), batch 8, stress on all 8. Report structures/s, E/F/S inference latency, peak memory, and the training wall time from step 1/3.
- **Goal 4.** Map to `proof/APUF/Geometry/{RadialInvariant,AngularInvariant,QuadrupoleInvariant}.lean`, `Physics/DerivativeContract.lean` and `Complexity/LowRankBounds.lean`, each paired with the executable test that exercises it. C2 changes K only, so the existing statements cover it if they are K-generic; I4 confirms this.
- **Goal 5.** Accuracy is claimed for elemental Li only, on a split marked `--allow-unrepresentative`. Nothing cross-element is claimed. MatterSim's active-parameter count is reported: the driver sums `numel` and lists any parameter whose leading dimension equals its element vocabulary.

## 6. Implementation needed before step 0 (later turn; no change to model behaviour), and deferrals
**Implementation items.**
- **I1.** A `grad-balance` subcommand in `diagnose_v071.py`, reusing `training_sample_loss`, with the outputs listed in 0c.
- **I2.** Logging-only fields in the trainer's epoch record: clip fraction, norm p50/p90/max, AdamW update-norm. A smoke test must show an identical loss trajectory.
- **I3.** `tools/constant_baseline.py`; `eval-ckpt --per-frame-out` with merged-group ids; `tools/group_bootstrap.py`. All of them read only the named splits.
- **I4.** Contract tests parametrised by a checkpoint config.
- **I5.** `--hidden/--rank/--radial-channels/--cutoff/--angular-species-rank` flags for the benchmark. Its hard-coded 32/4/3/4.5 stays the default.

**Deferred.**
- A1/H-T: low projected yield (finding 1).
- A2: a different question.
- B1–B3, rank 9, max_z trimming: capacity questions that first need active-parameter accounting. Trimming max_z would also trade away goal 5.
- C1: void on Li.
- ℓ = 3 angular order and cutoff 6 Å: new code or new edge counts, for the next stage.
- Stacking: one finalist only.
- Cross-element accuracy: needs a measured multi-element system.
