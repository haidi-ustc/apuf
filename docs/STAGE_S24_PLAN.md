# Stage s24 plan — objective parity, stress-gap diagnosis, throughput attribution (HEAD 910f4b0)

Frame: PLAN §0.2 goals 1–3 and §3.1a. Li is the instance, not the subject. Every finding is stated as a property
of a loss recipe, a representation or an implementation, with "observed on grouped elemental Li" attached.
Parameter counts are always given as **active / total**: APUF 8 739 / 80 601, MatterSim ~70 000, CHGNet computed
the same way in W1. No force or stress head. The test split is opened once per frozen configuration and never
used for selection. Outputs go to `results/s24/<workstream>/`.

## Starting facts (driver-measured, not re-derived)
- Finalist λ_S = 2e-4 GPa²: E 5.38 % ± 0.21, F 13.10 % ± 0.34, S 7.50 % ± 0.67 (3 seeds). MatterSim: 10.08 / 13.02 / 4.84 %.
- Force floor: λ_S 1e-4 and 2e-4 give the same valid force (0.018346 vs 0.018351). Stress gets monotonically worse as λ_S falls.
- APUF 20.1 steps/s, 239 MB. MatterSim 44.1 steps/s, 476 MB. Same host, B = 8.
- Code fact: graphs are built once (`make_cache`, `train_apuf.py:106`), but each step runs B separate forwards and
  B `create_graph` backwards (`:574-590`). Per-step neighbour construction is therefore *not* the expected cost. The
  per-structure loop is the leading suspect, and W3 must measure it before anything is changed.

## W1 — gradient-share protocol for all three frameworks
**Probe.** New `tools/grad_share.py` with one adapter per framework, all fed by one shared panel. The panel is
8 batches × 8 frames drawn from the train split with `grad_balance_panel(seed=0)`. Every frame carries stress. The
frame IDs are written into the artefact.
- `apuf` reuses `diagnose_v071.py grad-balance` (`training_sample_loss`), so nothing is reimplemented.
- `mattersim` loads the saved state into `Potential` and takes the energy/force/stress terms from the pinned
  version's own loss routine (located by reading the installed source at implementation start). Targets go
  through the same `AtomScaling` the harness fitted.
- `chgnet` builds the harness's `Trainer` criterion (`CombinedLoss`) and reads its per-term outputs.

For each term t and batch, the probe computes g_t = ∂(λ_t L_t)/∂θ with `torch.autograd.grad(retain_graph=True)`.
It records:
- ‖g_t‖ and share_t = ‖g_t‖ / Σ‖g‖;
- pairwise cosines;
- whether the summed gradient would be clipped at the framework's clip value;
- a **parity residual**: ‖Σ g_t − g_framework‖ / ‖g_framework‖, where g_framework comes from that framework's own
  total loss on the same batch.

**Artefact:** `results/s24/gradshare/<model>_<ckpt-tag>.json`, with the framework version, checkpoint hash and panel
IDs. **Prerequisite:** the harness saves the selected checkpoint of every model. MatterSim currently keeps it in
memory (`compare_mattersim_scratch.py:251`), and CHGNet writes it to a temp directory. If the s19 checkpoints were not
persisted, rerun one seed-42 copy of each at nominal weights (≈ 1.5 GPU-h). These reruns double as a check that the
s19 rows reproduce.

**A framework that cannot expose per-term gradients.** Any autograd model can if its loss terms are reachable. If
the parity residual is above 1e-4 (float32), or a term cannot be isolated without editing the framework, the row is
published with `objective: unmeasured` and its weight stays at the nominal value. It is never dropped from the table
and never tuned blind.

**Comparability rule (recommended).** Equal gradient shares are not a usable target: shares drift during training
(APUF went from 98 % to 40 % stress after retraining at 6e-4). Forcing one functional form on all three would mean
editing two external frameworks. The rule is instead **equal tuning budget over a declared share grid**:
1. The probe on each model's nominal-weight checkpoint gives g_S(λ) ∝ λ_S. From that, solve for the λ_S that put the
   stress share at **10 %, 40 % and 80 %** on that model's panel. This is closed-form and needs no fits.
2. Train each model at those three λ_S values (seed 42) and re-probe each result, so the achieved share is
   reported next to the target. Existing APUF runs at 6e-4 and 2e-4 are reused if their measured shares fall
   within ±10 points of a grid value.
3. On **valid**, select by a score declared now: the unweighted mean of the E, F and S errors, each normalised by
   the constant-baseline denominator (`tools/constant_baseline.py`). Rerun the selected point at seeds 43/44, then
   open test once.
4. The published table has two blocks. **Native** is today's nominal-weight rows plus their measured shares.
   **Share-matched** is the selected rows plus all three valid Pareto points per model. Columns: active/total
   parameters, steps/s, structures/s, wall time, peak memory.

`benchmarks/compare_three_models.py` gets a `--stress-weight-per-model` option, and the share grid is recorded in
its JSON. Regenerating the table means running the harness on a recorded weight file; there are no hand edits.

## W2 — stress-gap diagnosis (no hyperparameter first)
All steps use valid and train per-frame predictions from `diagnose_v071.py eval-ckpt --per-frame-out` for the 3
finalist seeds, plus MatterSim per-frame predictions. MatterSim needs a small `--per-frame-out` added to its
harness evaluation.

| # | measurement | cost | rules in / out |
|---|---|---|---|
| D1 | Split the stress error into bias² and variance, per component. Project the residual onto hydrostatic p = tr σ/3 and the deviatoric part; separate diagonal from off-diagonal. | CPU, minutes | Mostly hydrostatic bias points to the E(V) slope or the cutoff. Mostly deviatoric or off-diagonal points to angular resolution (ℓ ≤ 2). |
| D2 | Train vs valid stress error, same checkpoint | in D1 | Train ≈ valid means underfit (representation or optimisation). Train ≪ valid means a generalisation problem, and capacity work is the wrong lever. |
| D3 | Regress \|residual\| on volume/atom, N, mean coordination and \|σ_label\|, with group bootstrap CIs (`tools/group_bootstrap.py`) | CPU | A density trend points to the cutoff or envelope. A size trend points to extensivity or normalisation. No trend points away from geometry. |
| D4 | Per-frame residual correlation, APUF vs MatterSim | CPU | High correlation means shared hard frames or label noise, which bounds what any model can gain. Low correlation means the gap is APUF-specific. |
| D5 | Per-edge virial attribution: Σ r_ij ⊗ ∂E/∂r_ij binned by r/r_c, checked against autograd stress (it must reproduce it exactly), then the residual correlated with the virial share from r > r_c − 1 Å | ≈ 20 GPU-min + a test that the decomposition sums to the strain derivative | A large near-cutoff share that tracks the residual makes the strain derivative through the envelope the weak link. Otherwise it is ruled out. |
| D6 | Envelope sensitivity: retrain with cutoff ± 0.5 Å, or a softer decay (at most 3 fits, valid only) | 3 × 55 GPU-min | Runs **only if** D1 says hydrostatic, or D3/D5 implicate the cutoff. Kill: both variants within 1 seed-sd (0.67 %) of the finalist's stress. |

Findings are written as recipe/representation properties. No Li-specific density or size bins are tuned. A D1 result
pointing at angular order is recorded as the motivation for the deferred ℓ = 3 work, not acted on here.

## W3 — throughput attribution and fix
**Attribution.** New `tools/profile_step.py` runs the *real* training step, on real train frames, on the GPU host.
It records the card name, driver, clocks and TF32 state. Phases are timed with CUDA events, median/p90 over ≥ 200
warm steps:
1. batch assembly / H2D;
2. neighbour use, plus a check that no per-step rebuild occurs;
3. energy forward;
4. force autograd;
5. stress autograd;
6. `create_graph` backward;
7. clip and optimizer;
8. validation as a fraction of each epoch.

`torch.profiler` gives the kernel count per step and the GPU-busy fraction. Wall time minus busy time is the
launch/Python overhead. The same profile runs on MatterSim's step: collation and three-body indices per batch,
forward, backward, optimizer and EMA.

**Scaling.** B ∈ {1, 2, 4, 8, 16, 32} and hidden ∈ {32, 64, 128} at fixed rank, for both models. Each point
records ms/step, structures/s, kernels/step and peak memory. Being launch-bound is *defined* as: busy fraction
< 50 %, ms/step roughly linear in B with a constant per-structure kernel count, and flat in width.
Cost ≈ 2 GPU-h, no fits.

**Fix (conditional on attribution).** If the per-structure loop dominates, implement F1: one batched forward over
the disjoint union of the B graphs. That means a structure index on atoms and edges, one force autograd, and per-structure
strain [B, 3, 3] for the stress-selected frames. The loss is identical. Parity gate: in float64, per-structure losses
and parameter gradients match the loop path to 1e-10 relative on the W1 panel; finite-difference and invariance
tests pass; the loop path stays as the reference (§0.3). If attribution points elsewhere, the fix targets the named
phase instead, and F1 is not built on speculation.

**"Efficiency fixed" (goal 3).** At B = 8 on the same host and harness, APUF training throughput is ≥ MatterSim's:
≥ 44.1 steps/s and ≥ 353 structures/s. A seed-42 retrain on the new path must land within 1 seed-sd of the finalist on
valid E/F/S, and peak memory must stay ≤ 476 MB. B = 32 throughput is reported for both models as well. Falling
short means the result is published as "APUF is k× slower per structure", with the attributed cause.

## Ordering, cost, kill criteria (one GPU; T_APUF ≈ 55 min/fit now, MatterSim ≈ 30; CHGNet measured in W1)
| step | content | GPU cost | kill / gate |
|---|---|---|---|
| 1 | W2 D1–D4 + W3 attribution/scaling (no fits) | ≈ 3 h | none; cheap, and the results decide steps 3 and 5 |
| 2 | W1 harness checkpoint saving, probe for 3 models, parity | ≈ 2 h (incl. nominal reruns) | a framework failing parity after 1 working day → `objective: unmeasured`, continue |
| 3 | W3 fix + parity + seed-42 retrain | ≈ 1.5 h | < 1.3× steps/s at B = 8, or parity fails → revert to loop path, publish attribution only |
| 4 | W2 D5; D6 if gated | 0.3 h (+ ≤ 3 h) | D6 kill as above |
| 5 | W1 share-matched comparison: 3 shares × 3 models (seed 42), then 2 more seeds of each selected point | ≈ 9–11 h (APUF share shrinks if step 3 lands) | a model whose nominal share is already inside a grid band skips that fit |

Step 3 comes before step 5, so the published accuracy and the speed claim come from one code path. The stage GPU
cap is 20 h. Past it, the driver closes on what has been measured.

**Equal budget.** The primary comparison is equal structures seen (same epochs × steps × B), with wall time reported.
If APUF is still slower after step 3, add one wall-matched MatterSim run (seed 42), labelled as such.

## Out of scope this stage
- force or stress heads;
- ℓ = 3 or other descriptor changes;
- new datasets or elements;
- mixed precision, `torch.compile`, custom CUDA/Triton kernels;
- editing MatterSim or CHGNet loss code;
- any selection on test.

## Claims that stay unsupported at stage end
- anything beyond a single composition: no generality across elements or compositions (goal 5 untouched);
- stress parity with MatterSim, unless step 5 shows it;
- "faster than MatterSim", unless the W3 criterion is met — and even then only for training at the measured batch
  sizes, on this host's card;
- MD-scale inference throughput (large N);
- a global λ optimum: only the three-point Pareto set is measured;
- any causal claim from D3/D4 correlations without the D5/D6 intervention.
