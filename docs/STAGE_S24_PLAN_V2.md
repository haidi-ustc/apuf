# Stage s24 plan v2 — common objective, stress-gap cause, throughput (HEAD 910f4b0; replaces `STAGE_S24_PLAN.md`)

Frame: PLAN §0.2 and §3.1a. Li is the instance. Every finding is stated as a property of a loss, representation
or implementation, "observed on grouped elemental Li". Parameter counts are **active / total** (APUF 8 739 / 80 601).
No force or stress head. Selection uses valid only; test is opened once per frozen configuration. Outputs go to
`results/s24/`.

**Status: accepted with one driver scope cut (binding).** The harness-side reference-loss training loop (§2 below,
struck) is off the critical path: it would be a statement about our loop, not about their models. In its place each
framework's own criterion is evaluated on the *same* predictions and its stress weight is **calibrated** so that its
stress term equals the reference term (`--stress-weight-calibrated`). Every model then trains in its own loop with its
own optimizer, scheduler, clipping and EMA. A framework whose criterion is not a positive multiple of the reference for
some term is reported as `objective: partially matched, factor varies with batch`. A custom loop is a fallback only,
and needs a separate driver decision.

**Code facts read at implementation (MatterSim 1.2.0 `Potential.loss_calc`, CHGNet 0.4.2 `CombinedLoss`), to be
confirmed by the conformance test on the GPU host:**
- Both use plain MSE terms: energy per atom, and stress over all nine entries in GPa.
  - In prediction space these equal the reference energy and stress terms when every frame is stress-labelled, so the
    expected stress calibration factor is **1.0** for both.
  - CHGNet does **not** divide terms by their RMS.
  - MatterSim's `AtomScaling` is a fixed shift/scale *inside* the model, so it does not change the objective.
- Both **pool the force MSE over all atoms of the batch**. The reference averages per frame first. The ratio therefore
  varies with the batch's atom counts, so the force term is not steerable by weight: both frameworks are expected to be
  "partially matched (force)".
- MatterSim cannot express per-frame stress masks or a stress subset. CHGNet masks unlabelled stress through NaN but
  returns NaN when no frame in the batch is labelled.
- Consequence, if the factor measures 1.0: the s19 finalist row (APUF at λ_S = 2e-4) was compared with comparators
  at the harness's nominal 0.1, per the stage brief. That is a 500× stress-weight difference, not a matched objective.
  The matched rerun must give the comparators the calibrated weight, not the nominal 0.1. The baseline rows at 0.1 were
  matched on energy and stress and differ only in force pooling.

## 1. Findings adjudication
**F1 (blocker) — accepted.** A gradient share is a local statistic, not invariant to parameter scaling. Matching
it fixes neither the E/F balance nor the Adam update; adapter parity cannot tell two objectives apart; and the APUF
reuse band was a looser eligibility rule than the comparators got. The share grid is removed. §2 defines a
**reference loss in prediction space** and tests each framework's criterion *value* and *derivative with respect to
predictions* against it on deliberately unequal frames. A passing framework trains under that loss; one that
cannot expose both is reported as "native objective, equal tuning opportunity, common validation score", never as
"matched". The gradient-share probe remains a diagnostic only.

**F2 (major) — accepted.** The cost of the per-structure loop is unmeasured. `src/apuf_invariant.py:300`
(`bool((volume>1e-12).detach())`) forces a host sync on every stressed frame, which is 8 per update under the
current recipe. A sync census and a one-line A/B of that check come first. Batching waits for the attribution,
and it is gated on the replay test in §4, which extends codex's list with zero-stress batches, all-stress batches
and a partial final batch. Corrected arithmetic: matching MatterSim means removing **54.7 %** of APUF's elapsed
time (1 − 19.6/43.3).

**F3 (major) — accepted.** `diagnose_v071.py` drops the sign at `:307-339`. D5 decomposed the *predicted* virial
against labels that only constrain the total, so it could not separate envelope, radial response and readout.
Changing r_c also moves the Gaussian centres and widths (`apuf_invariant.py:79-81`) and the neighbour counts.
Under v2, W2 exports signed components and reports error *in excess of MatterSim* on the same frames. D5 and D6
are replaced by two interventions decided in advance: (a) **envelope shape at fixed r_c and rank** (the `decay` in
`cutoff_env·exp(−r/decay)`) and (b) **a rank control at fixed envelope**. Margins come from the **valid** seed sd
(step 0), not the 0.67 pp test sd. An adopted change is re-baselined for throughput and memory in the same commit.

**F4 (blocker) — accepted.** `--max-steps-per-epoch` counts frames (1500 frames = 188 updates). The rates are
**APUF 19.6 structures/s** (60 000 / 3 063.4 s) and **MatterSim 43.3 structures/s** (60 000 / 1 385.5 s), ratio
2.21×. Every speed figure is structures/s on the same ordered frame IDs, full E/F/S, paired, with a CI on the ratio;
atoms/s and the frame-size histogram (8–32 atoms) alongside. Equal-visits and equal-elapsed orderings are both
published unconditionally. No speed claim rests on one run or one seed.

## 2. W1 — common objective in prediction space
**Reference** `tools/reference_loss.py` (framework-free). For B frames in sampled order:

L = λ_E·(1/B)Σ_b (ê_b − e_b)² + λ_F·(1/B)Σ_b mean_{3N_b}(F̂ − F)² + λ_S·(1/n_S)Σ_{b∈S} mean_9(Ŝ − S)²

Energy is per atom (eV/atom). Force is in eV/Å, averaged over each frame's own 3N_b components before frames are
averaged (no pooling). Stress uses all nine entries in GPa, tensile positive. S is the first `stress_per_batch`
stress-labelled frames in sampled order, n_S = max(1, |S|). λ_E = λ_F = 1, λ_S ∈ {6e-4, 2e-4} GPa². This is
APUF's current rule, written down explicitly.

**Conformance test** `tests/test_reference_loss_conformance.py`, one per adapter, float64, no training. Frames with
N ∈ {2, 8, 32}, residuals spanning 10⁻⁴–10¹, batches with zero/one/all stress labels; value and ∂L/∂(ê, F̂, Ŝ) must
match the reference to rtol 1e-10, atol 1e-12.
APUF is tested as the sum of `train_apuf.sample_criterion` over the batch. MatterSim (`Potential.loss_calc`) and
CHGNet (`CombinedLoss`) are called directly on the same float64 prediction tensors (`tools/criterion_conformance.py`).
~~MatterSim and CHGNet use a harness-side loop~~ (removed by the driver scope cut). **Calibration:** on a fixed panel of
real predictions (`criterion_conformance.py panel|terms|merge` → `results/s24/calibration.json`), the per-batch ratio of
each framework term to the reference term gives the factor. The calibrated weight λ_ref/factor is used only for terms
whose ratio is constant across batches. The harness passes it as each model's own stress weight.

**Fallback.** An adapter still failing after one working day runs its native loop with the same λ_S candidates
(mapped through its documented unit) and the same validation score, labelled as in F1.

**Selection.** Every model gets λ_S ∈ {6e-4, 2e-4} at seed 42 (APUF reuses existing runs). Per model, valid picks
by a score declared now: the unweighted mean of E, F, S errors, each normalised by its constant-baseline
denominator. The pick runs at seeds 43/44, then test opens once. Disclosed asymmetry: rule and candidates come from
APUF's history.

## 3. W2 — stress-gap cause
- **Export.** `eval-ckpt --per-frame-out` gains signed stress (9-entry, 6-component, hydrostatic p = tr/3,
  deviatoric), frame/group IDs, N, volume/atom and mean coordination. Same export in the MatterSim evaluation;
  3 APUF finalist seeds and 3 MatterSim seeds.
- **Location (CPU).** Each metric is APUF minus MatterSim on the same frames, with group-bootstrap CIs
  (`tools/group_bootstrap.py`): excess bias² and variance per component; hydrostatic vs deviatoric and diagonal vs
  off-diagonal excess; train vs valid excess (underfit vs generalisation); excess trends against volume/atom, N and
  |σ_label|; per-frame residual correlation. These *locate* the gap; they establish no cause.
- **Cause, by design.** Two valid-only fits at seed 42 against the finalist (λ_S = 2e-4):
  (a) **envelope shape**: decay 2.0 → 4.0 Å at r_c = 5 Å, rank 8, via a new `--envelope-decay` saved in the
  checkpoint config and covered by the config-contract test (centres, widths and edges unchanged);
  (b) **capacity**: rank 8 → 12 at decay 2.0, active count reported.
  Only (a) helps → envelope; only (b) → capacity; both → confounded; neither → neither lever on this instance.
  "Helps" = valid stress better by > M = 2 × valid seed sd, E and F not worse by > M; confirmed at seeds 43/44.

## 4. W3 — throughput
1. **Sync census.** `torch.cuda.set_sync_debug_mode("warn")` over 50 updates lists every sync point per update.
2. **One-line A/B.** Replace the volume check with `torch._assert_async`; paired structures/s on the same frame IDs.
3. **Attribution.** `tools/profile_step.py` times each phase of the real update with CUDA events: batch assembly
   and H2D, energy forward, force and strain grads, `create_graph` backward, clip + AdamW, validation share of the
   epoch. `torch.profiler` reports CPU dispatch time, sync waits, kernels per update and GPU-busy time as separate
   categories, so "Python" and "sync" are not lumped together. MatterSim's update is profiled the same way.
4. **Scaling.** B ∈ {1, 2, 4, 8, 16, 32}, hidden ∈ {32, 64, 128}: structures/s, atoms/s, kernels/update, peak memory.
5. **Batched forward,** built only if items 1–4 attribute at least half of the remaining gap to per-frame
   dispatch. Replay gate: identical weights, AdamW state and frame order. In float64, losses, gradients and the
   post-step parameters must match the loop path to rtol 1e-10. A 200-update float32 replay must match to rtol
   1e-5. It must hold for unequal N, partial final batches, zero-/one-/all-stress batches and mixed periodicity,
   and preserve per-frame cell, shifts, symmetric strain and volume, the force mean over 3N, the denominator B, and
   S and n_S. The loop path stays as the reference implementation.

**"Efficiency fixed".** Same host, same ordered frame IDs, B = 8, full E/F/S: the paired APUF/MatterSim
structures/s ratio over ≥ 3 timing repeats × 3 seeds has 95 % CI lower bound ≥ 1.0; peak memory ≤ MatterSim's; a
seed-42 retrain on the new path within M on valid E, F, S. Otherwise publish "APUF is k× slower per structure [CI]"
with the attributed phase.

## 5. Order, GPU cost, kill criteria
Fit cost today: APUF ≈ 55 min, MatterSim ≈ 30 min, CHGNet t_C (read from `results/three_model_common_v072/chgnet.json`
in step 0; budgeted at ≤ 60 min).

| step | content | GPU-h | kill / gate |
|---|---|---:|---|
| 0 | provenance; valid eval of 3 finalist seeds → valid sd → M; signed export; persist and rerun MatterSim/CHGNet checkpoints if missing | 0.5 (+1.5) | none |
| 1 | sync census + volume-check A/B + attribution + scaling (no fits) | 2.5 | none |
| 2 | reference loss + conformance tests (no fits) | 0.2 | an adapter failing after 1 day → fallback label |
| 3 | batched path + replay gate + seed-42 retrain | 1.0 | gate fails, or paired speedup < 1.3× → keep the loop path, publish attribution |
| 4 | W2 location analysis (CPU) + arms (a) and (b) | 2 × 0.9 | arm not past M → not confirmed, no further fits |
| 5 | W1 comparators: 2 candidates × 2 models at seed 42, then 2 seeds of the selected setting × 2 models | ≈ 4–6 | — |
| 6 | paired throughput benchmark; equal-elapsed runs (budget = APUF elapsed, selected λ_S) for each comparator, 3 seeds | 1 + ≈ 2.5–5 | — |
| 7 | W2 confirmation seeds for a passing arm | ≤ 1.8 | only if step 4 passes |

Total ≈ 15–20 GPU-h; cap 20 GPU-h, at which the driver closes on what is measured. Existing APUF runs (λ_S 6e-4
seed 42; 2e-4 seeds 42–44) are reused; if step 3 lands, the finalist seeds are rerun on the new path (≈ 25 min each).

## 6. Out of scope
Force or stress heads; ℓ = 3 or other descriptor changes; changing r_c; new datasets or elements; mixed precision,
`torch.compile`, custom kernels; editing framework source; selection on test.

## 7. Claims this stage will not support
- "Same objective" for a fallback-labelled framework; optimality of any λ outside the two candidates; tuning
  fairness beyond the disclosed asymmetry (candidates came from APUF's history).
- Anything across elements or compositions: one instance only.
- A stress-gap mechanism beyond "envelope", "capacity", "confounded" or "neither on this instance"; location
  correlations are not causes.
- "Faster", unless the §4 CI criterion holds, and then only for training at the measured B on this host's card;
  nothing about MD-scale inference.

## 8. First steps if accepted
1. Step 0: provenance, valid seed sd → M, signed export in `diagnose_v071.py`, checkpoint persistence in both
   comparator harnesses.
2. Sync census and the volume-check A/B.
3. `tools/profile_step.py` attribution and scaling (APUF and MatterSim).
4. `tools/reference_loss.py` + conformance tests for all three adapters.
5. Batching decision from step 3, then the replay gate.
6. Arms (a)/(b), W1 comparator fits, paired throughput and equal-elapsed runs.
