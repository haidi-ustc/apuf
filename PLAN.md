# APUF — Comprehensive Research, Engineering, and Validation Plan

**Document type:** Agent-executable master development plan  
**Baseline reviewed:** APUF-Lite v0.7.2 mathematical specification and three-model experiment; v0.7.0 source archive  
**Plan date:** 2026-12-01  
**Status:** Proposed roadmap; all future thresholds are targets to be validated, not claims of achieved performance

---

## 0. Mission and operating principles

### 0.1 Mission statement

APUF (Atomic Potential Universal Foundation) is intended to become a lightweight, low-rank, invariant, conservative, computationally efficient, and mathematically verified framework for machine-learned interatomic potentials.

The central research hypothesis is:

> A carefully designed hierarchy of low-rank radial and angular invariants, combined with a single differentiable scalar energy and rigorously validated derivatives, can provide a useful accuracy/efficiency trade-off without requiring a large high-order equivariant tensor network.

The long-term objective is not merely to win one benchmark on Li. It is to establish a reusable architecture and evidence base that can be evaluated across chemical elements, compositions, structures, thermodynamic conditions, and hardware.

### 0.2 Five top-level goals

1. **Representation:** obtain expressive local atomic environments using compact low-rank many-body invariants rather than relying on complex high-order equivariant tensor networks.
2. **Physical consistency:** predict one scalar total energy; derive forces and stress from that same energy.
3. **Efficiency:** deliver reproducible training and inference performance on accessible research GPUs, including RTX 4090 D-class hardware.
4. **Formal assurance:** use Lean 4 to formalize core mathematical properties and connect those specifications to executable numerical tests.
5. **Generality:** develop and validate cross-element and cross-composition generalization, without treating a broad atomic-number embedding table as evidence of universal accuracy.

### 0.3 Non-negotiable development principles

- Never weaken physical or mathematical correctness to improve a benchmark number.
- Never tune on the test set. Test data is opened only for final, frozen evaluations.
- Every reported result must identify source commit, data manifest/hash, split, seed, model configuration, checkpoint-selection rule, software environment, hardware, precision, and evaluation script.
- Keep energy, force, and stress derived from the same scalar energy. Do not add independent force/stress heads as a shortcut.
- Preserve a dense/reference implementation when optimizing sparse or fused kernels.
- Separate mathematical theorem, implementation contract, numerical test, empirical observation, and conjecture. Do not describe one as another.
- Every optimization must have a correctness parity test and a measured performance result.
- Every architecture change must have a matched ablation. Avoid stacking several untested changes into one release.
- Prefer small, reviewable, reversible changes. Keep old checkpoints loadable or provide an explicit migration tool.
- Do not claim “universal”, “DFT-accurate”, “formally verified implementation”, “GPU accelerated”, or “faster” without the evidence defined below.

---

## 1. Evidence-based baseline assessment

This section records what the supplied materials support. It is the starting point for the agent, not a substitute for re-running the checks.

### 1.1 Materials actually available

| Material | What it contains | Important limitation |
|---|---|---|
| `APUF-Lite-v0.7.2-Mathematical-Theory.tex` | v0.7.2 geometry, LECER/radial features, first/second angular Gram invariants, energy/force/stress definitions, stress units, training loss, Lean boundary | Mathematical specification, not the complete Python source tree |
| `three_model_common_v072.tar.gz` | APUF checkpoint and logs, per-epoch training history, MatterSim and CHGNet results, comparison report, run README | Result archive, not the complete v0.7.2 source checkout or all original input files |
| `APUF-Lite-v0.7.0-pes.zip` | Full v0.7.0 Python implementation, tests, Lean project, docs, scripts, benchmark tools, historical results | Not guaranteed to be byte-for-byte the code used for the v0.7.2 run |

**Mandatory first action:** obtain or identify the exact v0.7.2 source commit used for the archived training run. Until then, use the v0.7.0 source only as a code-navigation and historical reference. Do not silently label v0.7.0 code as v0.7.2.

### 1.2 v0.7.2 architecture supported by the mathematical specification

For a periodic directed edge \(e=(i,j,S_e)\), using row-vector cell convention:

\[
d_e=r_i-(r_j+S_eH),\quad r_e=\|d_e\|_2,\quad u_e=d_e/r_e.
\]

The edge list must include all required periodic images within the neighbor-list radius, including nonzero periodic self-images, and exclude only the zero-shift self-edge.

The total energy is an atomic sum:

\[
E_\theta(Z,R,H)=\sum_i\epsilon_{i,\theta},
\qquad
\epsilon_i=\mu_{Z_i}+\epsilon_i^{rad}+\epsilon_i^{ang}.
\]

The radial representation includes:

- learned neighbor-element embedding \(b(Z_j)\);
- center-element embedding \(e(Z_i)\);
- low-rank center-conditioned map \(A_{Z_i}\);
- LECER-like aggregate \(v_i=\sum_e f_c(r_e)e^{-r_e/\lambda}b(Z_j)\);
- element-blind Gaussian shell densities \(\rho_{ik}\);
- species-conditioned radial shell descriptors \(D_{ik}\).

The first angular moment and its Gram invariant are:

\[
M_{ik}=\sum_e g_k(r_e)f_c(r_e)\beta_{e,k}u_e,
\qquad G^{(1)}_{i,kl}=M_{ik}\cdot M_{il}.
\]

The traceless second angular moment and its Frobenius Gram invariant are:

\[
Q_{ik}=\sum_e g_k(r_e)f_c(r_e)\beta_{e,k}
\left(u_eu_e^T-\frac{I}{3}\right),
\qquad
G^{(2)}_{i,kl}=\langle Q_{ik},Q_{il}\rangle_F.
\]

The angular species gate is factorized:

\[
\beta_{e,k}=\operatorname{sigmoid}
\left(a_{Z_i,k}+\langle c_{Z_i,k},d_{Z_j}\rangle\right).
\]

The specification explicitly does **not** claim that these low-order Gram descriptors form a complete ACE invariant basis or uniquely identify every local environment. Because the descriptors are O(3)-invariant, mirror-related chiral environments are not distinguished.

### 1.3 Unified conservative energy

The physical contract is:

\[
F_i=-\frac{\partial E_\theta}{\partial r_i}.
\]

For symmetric infinitesimal strain \(\epsilon\), positions and cell are transformed consistently. The tensile-positive stress convention is:

\[
\sigma=\frac{1}{V}\operatorname{sym}
\left(\frac{\partial E_\theta}{\partial\epsilon}\right)_{\epsilon=0},
\qquad V=|\det H|.
\]

The specified conversion is:

\[
1\ {\rm eV/\AA^3}=160.21766208\ {\rm GPa}.
\]

The data pipeline must audit source-specific stress sign, unit, Voigt ordering, shear convention, and cell convention. A loss weight must never be used to hide a label convention error.

### 1.4 v0.7.2 three-model result

The archived run used an NVIDIA GeForce RTX 4090 D, CUDA, TF32 disabled, seed 42, a shared sequential Li split, and 6007/751/751 train/validation/test structures. The run README says the original 7509-frame Li trajectory was split sequentially, with all frames carrying energy, forces, and stress. The training set contains Li8/Li12/Li16/Li32 structures.

| Model | Parameters | Training wall time | Test E MAE (eV/atom) | Test F MAE (eV/Å) | Test S MAE (GPa) |
|---|---:|---:|---:|---:|---:|
| APUF-Invariant | 80,601 | 449.7 s | **0.006791** | 0.020319 | 0.121276 |
| MatterSim M3GNet, scratch | 75,593 | 597.7 s | 0.010832 | **0.015627** | **0.099692** |
| CHGNet, scratch | 72,733 | 1574.8 s | 0.109498 | 0.076390 | 0.285998 |

Interpretation:

- APUF has the lowest energy MAE in this one Li experiment.
- MatterSim has lower force and stress MAE.
- APUF's training wall time is about 24.8% lower than MatterSim's in this run.
- Parameter counts are similar, but parameter count is not effective capacity or inference speed.
- CHGNet's checkpoint selection was based on validation energy MAE, unlike the other frameworks' selection criteria. Its result must be treated as a protocol-specific scratch baseline, not as a statement about the general capability of CHGNet.
- The three implementations have framework-specific optimizer, scheduler, EMA, clipping, normalization, and checkpoint-selection behavior. This is a common-objective comparison, not an identical-optimizer controlled experiment.
- A single seed and one chronological trajectory split do not establish robustness or broad generalization.
- The sequential split is useful as a temporal holdout, but adjacent frames may be correlated. It does not replace structure-family, composition, or out-of-distribution tests.

The archived constant energy predictor MAE is 0.11020 eV/atom on the test split. Always report the constant baseline alongside energy MAE.

### 1.5 Existing v0.7.0 engineering evidence

The v0.7.0 archive documents:

- 67 Python unit tests reported passing in its feedback record.
- Dense/sparse energy, force, and stress parity tests.
- Rotation, reflection, and atom-permutation numerical tests.
- Force/stress finite-difference tests.
- ASE integration, Lean build, and RTX 4090 D execution were marked `NOT_RUN` in the packaged feedback environment.
- A CPU-only synthetic sparse-vs-dense diagnostic showed fewer candidate edges and faster timed phases, but excluded graph construction and was not a GPU result.
- The v0.7.0 README explicitly states that its new v0.7.0 geometry had not yet been DFT-retrained in that source package; do not copy historical v0.6.8 metrics into v0.7.0.
- The v0.7.0 Lean files include useful abstract results, but some statements are definitions or conditional lemmas rather than end-to-end proofs of the executable model.

### 1.6 Main gaps to resolve

1. Exact v0.7.2 code-to-checkpoint provenance.
2. Independent multi-seed and split robustness.
3. Better force/stress accuracy without sacrificing energy accuracy.
4. Descriptor capacity and failure modes, including mirror/chirality limitations.
5. GPU training and inference profiling on target hardware.
6. Lean coverage of concrete geometry and physical transformation rules.
7. Data coverage and true cross-element generalization.
8. MD stability, extrapolation detection, and long-range physics limitations.
9. A reproducible release and model-card process.

---

## 2. Product definition and measurable success criteria

APUF must be developed as a layered scientific software system, not only as a neural network.

### 2.1 Layer A — mathematical specification

Owns definitions and assumptions for periodic geometry, descriptors, symmetry, energy decomposition, forces, stress, cutoff regularity, and low-rank complexity.

**Acceptance:** equations, symbols, tensor shapes, coordinate conventions, and assumptions are versioned and agree with code-level contracts.

### 2.2 Layer B — reference implementation

Owns the clearest correct implementation of geometry, descriptors, scalar energy, force/stress autograd, and data normalization.

**Acceptance:** deterministic tests; dense/reference calculations; finite-difference derivative checks; symmetry and periodic-image tests.

### 2.3 Layer C — optimized implementation

Owns sparse edge execution, GPU kernels, fused contractions, caching, mixed precision, and batched inference.

**Acceptance:** parity to reference within documented tolerances and repeatable speed/memory improvement on named hardware.

### 2.4 Layer D — formal verification

Owns Lean specifications and proofs for abstract mathematical claims, plus traceable links to numerical tests.

**Acceptance:** Lean build passes on pinned toolchain; every theorem is categorized by assumptions and scope; no theorem is described as proving code that it does not model.

### 2.5 Layer E — universal/generalization program

Owns multi-element datasets, composition splits, transfer evaluation, active learning, long-range extensions, and deployment.

**Acceptance:** independent evaluation on specified unseen elements/compositions/structures and published domain-of-validity statements.

### 2.6 Proposed performance targets (not achieved claims)

Use these as staged targets; first establish reliable baselines. A target may be revised only with written evidence and rationale.

| Area | Near-term target | Longer-term target |
|---|---|---|
| Li energy | Preserve test MAE near or below 0.01 eV/atom across seeds/splits | Improve while maintaining force/stress and MD stability |
| Li force | Reduce from 0.0203 toward ≤0.015 eV/Å | Match or improve strong scratch baselines under fair protocol |
| Li stress | Reduce from 0.121 GPa toward ≤0.10 GPa | Match or improve strong scratch baselines |
| Reproducibility | 3 seeds, fixed manifests, confidence intervals | independent datasets and external reproduction |
| GPU | establish phase-level 4090 D baseline and memory curve | measurable throughput gains with parity |
| Formalization | build all existing Lean modules; prove concrete O(3) and tensor facts | formalize differentiable energy symmetry consequences |
| Generalization | two-element and selected multi-element holdouts | broad chemistry with explicitly measured coverage |
| Deployment | stable ASE calculator and conservative MD tests | documented supported MD engines and domains |

Do not promise universal performance from a fixed numerical target. Accuracy is system-, dataset-, and application-dependent.

---

## 3. Agent workflow and repository governance

### 3.1 Required agent behavior

The coding agent must work in short phases. At the beginning of every phase:

1. Read this plan and the relevant source/docs/tests.
2. Inspect the current git status and branch.
3. Record the exact baseline commit and environment.
4. State the intended change and files to be touched.
5. Write or identify the tests that will fail before implementation.
6. Make the smallest change.
7. Run focused tests, then the relevant full suite.
8. Record commands, outputs, metrics, and any skipped tests.
9. Update the phase checklist and evidence ledger.
10. Stop at a failed gate; do not silently proceed to dependent work.

### 3.1a Role split (owner instruction, 2026-12-03)

Five top-level goals in §0.2 are the standing frame for every stage; a stage that cannot be traced to
one of them is out of scope, and no stage may trade goal 1 (compact low-rank invariants) or goal 2
(single scalar energy) for a benchmark number.

- **Claude is the developer agent** for every stage: plan revision, code, tests, docs, commit content.
- **Codex reviews and debates with Claude only at the beginning of a stage**, on the plan and its
  update — not during implementation and not as the end-of-stage gate. The stage-start exchange is:
  driver writes the stage plan → codex reads it read-only and files findings → Claude answers them and
  revises the plan → codex gets one further pass on the revision if the driver judges the objections
  material. Implementation starts only when the plan has survived that exchange.
- **The driver owns verification**: it runs the suite, the Lean typecheck, and every measurement on the
  GPU host, and it is the only party that reports numbers. A green suite is a regression signal, not a
  physics validation; stages are closed by measured evidence, not by the developer's summary.
- **Scope of claims (owner instruction, 2026-12-03): the dataset is an example, not the subject.** Li is
  the only system measured so far, but a finding must be stated as a general property — of the accuracy
  recipe, of capacity accounting, of throughput — with the system named as the instance in which it was
  observed. Do not tune to Li-specific structure (its density, coordination or size bins) unless the
  mechanism is shown to be general, and do not let a claim stand on one composition. Accuracy work and
  speed work are both in scope for every stage: a more compact model that is slower per step than the
  larger one it is compared with fails goal 3 regardless of its error.
- Roles are implemented by `driver/bin/stage_drive.sh`: the default path runs Claude as developer, and
  `--review` runs Codex read-only. The driver alone commits (§3.3).

### 3.2 Required repository documents

Maintain these files in the repository:

- `PLAN.md` — this master plan.
- `STATUS.md` — current phase, blockers, next action, owner/agent, date.
- `DECISIONS.md` — architecture and experiment decisions with rationale.
- `docs/MATHEMATICAL_SPEC.md` — canonical equations and assumptions.
- `docs/PHYSICS_CONTRACT.md` — energy/force/stress, units, sign, tensor order.
- `docs/DATA_CARD.md` — dataset provenance, license, coverage, split policy.
- `docs/EXPERIMENTS.md` — experiment index and immutable run IDs.
- `docs/LEAN_COVERAGE.md` — theorem inventory, assumptions, code/test links.
- `docs/PERFORMANCE.md` — hardware, software, profiling, throughput, memory.
- `docs/MODEL_CARD.md` — intended use, known limitations, supported elements/systems.
- `results/<run_id>/` — configs, manifests, logs, checkpoints, predictions, metrics.

### 3.3 Run ID convention

Use:

`YYYYMMDD_<dataset>_<split>_<model>_<change>_seed<seed>_<codehash>`

Every run must save:

- git commit and dirty-tree status;
- complete resolved configuration;
- data SHA-256 and frame IDs;
- split manifest and split-generation script;
- Python/PyTorch/CUDA/ASE/Lean versions as relevant;
- GPU name, driver, clocks/power mode if available;
- deterministic settings and TF32 state;
- training/validation/test metrics;
- selected checkpoint and selection rule;
- timing breakdown and peak memory;
- stdout/stderr and exception trace;
- predictions on evaluation sets for later paired analysis.

### 3.4 No silent changes

Do not change default cutoff, loss weights, descriptor flags, stress convention, precision, split method, or checkpoint-selection logic without:

- a decision record;
- a backward-compatibility note;
- matched baseline experiment;
- regression tests;
- changelog entry.

---

## 4. Phase 0 — recover and freeze the true v0.7.2 baseline

**Priority:** P0, mandatory before model changes.

### Tasks

1. Obtain the exact v0.7.2 source checkout or commit used to create `three_model_common_v072`.
2. Verify that the archived checkpoint reports `code_version=0.7.2`, 80,601 parameters, seed 42, sparse backend, skin 0.5 Å, radial scalars/species enabled, quadrupole enabled, angular species rank 4, and stress loss in GPa.
3. Compare v0.7.2 source constructor, forward pass, energy/force/stress routine, data pipeline, training loop, and config serialization with v0.7.0.
4. Verify checkpoint loading using the exact v0.7.2 code. Save a checkpoint-load report.
5. Reproduce the archived test metrics from the checkpoint and the exact test split. If split files are absent from the archive, recover them from the original source and verify frame IDs and hash; never regenerate and assume identical.
6. If exact source or exact split cannot be recovered, label the archived result “reported but not independently reproduced” and create a new baseline run. Do not claim exact reproduction.
7. Freeze a clean baseline tag and write `BASELINE.md`.

### Tests and deliverables

- `reports/v072_provenance.json`
- `reports/checkpoint_compatibility.md`
- `reports/reproduction_metrics.json`
- exact baseline environment lock file
- clean git tag for the verified baseline

### Gate 0

Pass only if the source/checkpoint/data provenance is resolved and the model can be loaded and evaluated without code/config ambiguity. If not, stop feature work and resolve provenance first.

---

## 5. Phase 1 — mathematical and physical contract hardening

**Priority:** P0. This phase protects every later result.

### 5.1 Periodic geometry and neighbor graph

Audit and test:

- row-vector cell convention and `S @ H` periodic translation;
- directed edge convention;
- periodic self-image inclusion;
- zero-shift self-edge exclusion;
- triclinic cells and partial PBC;
- duplicate edge/image handling;
- cutoff and skin semantics;
- graph completeness for all physical neighbors inside cutoff;
- graph rebuild condition under atom motion and cell deformation;
- edge consistency under homogeneous strain.

Add tests for:
- orthogonal and skewed cells;
- one-atom periodic cell with nonzero self-images;
- atoms crossing periodic boundaries;
- cell deformation while fractional coordinates remain fixed;
- distances just below, at, and just above cutoff;
- randomized dense-vs-sparse parity over many structures.

### 5.2 Descriptor invariance

Test the actual implementation, not only a symbolic formula:

- translation invariance;
- proper rotation invariance;
- reflection invariance (the current descriptors are O(3)-invariant);
- atom permutation invariance;
- periodic lattice basis transformations where supported;
- neighbor-list permutation invariance;
- numerical behavior under nearly coincident atoms and zero/near-zero distances.

Use randomized property tests with fixed seeds and retain failing geometries.

### 5.3 Cutoff regularity

The cosine cutoff is C1 at the cutoff but is not generally C2. Document this limitation.

Tests:
- value continuity at \(r_c\);
- first derivative continuity at \(r_c\);
- finite force around cutoff;
- Hessian behavior around cutoff, explicitly recording the expected second-derivative discontinuity.

Do not claim phonon/Hessian smoothness until a suitable higher-order smooth cutoff is implemented and tested.

### 5.4 Energy, force, and stress contract

For randomly generated small structures, compare autograd against central finite differences in float64:

- each force component;
- all six independent symmetric strain components;
- hydrostatic strain;
- shear strain;
- cell-volume derivative;
- stress symmetry;
- tensile-positive sign;
- eV/Å³ ↔ GPa conversion.

Use step-size sweeps, not one finite-difference step. Record truncation/round-off behavior and tolerances.

Required invariants:
- net force near zero for a translation-invariant isolated periodic energy;
- torque consistency where boundary conditions and periodic setup make the test meaningful;
- stress transforms as \(Q\sigma Q^T\);
- force transforms as \(QF\);
- energy invariant under \(R\mapsto QR\), \(H\mapsto QH\).

### 5.5 Label convention audit

Run a data-wide audit before training:

- detect energy units and total-vs-per-atom labels;
- force unit and atom ordering;
- stress unit and sign;
- Voigt ordering and shear factor convention;
- cell handedness and volume;
- missing/NaN labels;
- per-structure force and stress distributions;
- energy-vs-volume and hydrostatic stress-vs-volume consistency.

Do not infer label convention from file extension alone. Store source-specific conversion metadata in the data manifest.

### Gate 1

Pass only if:
- all current tests pass;
- new randomized geometry tests pass;
- dense/sparse E/F/S parity passes;
- force and stress finite differences pass in float64 over step-size sweeps;
- label audit has no unresolved sign/unit ambiguity;
- all tolerances are documented.

---

## 6. Phase 2 — dataset and evaluation protocol

**Priority:** P0 for credible science; can run alongside Phase 1.

### 6.1 Build a dataset registry

Each dataset must have a machine-readable card:

- source and citation/provenance;
- license and redistribution status;
- elements and compositions;
- number of structures and atoms;
- atom-count distribution;
- cell/PBC distribution;
- temperature, pressure, and phase if known;
- energy/force/stress label coverage;
- DFT functional, pseudopotential, cutoff, convergence settings if available;
- duplicate and near-duplicate statistics;
- structural-family/trajectory grouping;
- hash of original and processed data.

### 6.2 Split policies

Do not rely on one sequential split for all claims. Build at least four evaluation regimes:

1. **Chronological/trajectory holdout:** tests prediction on later frames from a trajectory.
2. **Grouped structure holdout:** keep correlated frames, trajectories, or relaxed descendants in one split.
3. **Composition holdout:** hold out selected compositions or element combinations.
4. **Chemical/environment OOD holdout:** hold out coordination motifs, phases, defect types, or temperature/volume regimes.

For every split:
- no exact duplicate across splits;
- no near-duplicate leakage where detectable;
- no test-driven preprocessing or reference-energy fitting;
- reference energies fit only on training structures;
- normalizers fit only on training data;
- validation used for hyperparameter/checkpoint selection;
- test used once for final frozen reporting.

### 6.3 Required baselines

For each dataset, report:
- training-mean constant energy predictor;
- composition-only linear energy baseline;
- simple radial baseline if practical;
- APUF variants;
- at least one strong established potential under a clearly stated protocol.

Distinguish:
- scratch training;
- pretrained zero-shot;
- fine-tuning;
- same-data training;
- same-budget training.

Do not combine these categories in one leaderboard without explicit labels.

### 6.4 Metrics

Report at minimum:

- total-energy MAE/RMSE;
- per-atom energy MAE/RMSE;
- force component MAE/RMSE and vector-norm error;
- stress component MAE/RMSE in eV/Å³ and GPa;
- hydrostatic and deviatoric stress errors separately;
- per-element and per-composition breakdown;
- error vs atom count, density, temperature, volume, coordination, and distance to training domain;
- constant/composition baseline ratio;
- 3+ seeds mean, standard deviation, and preferably bootstrap confidence intervals.

### Gate 2

Pass when the Li benchmark is reproducible and at least one grouped split is available. Multi-element development must not begin with an undocumented or leaky dataset.

**Gate 2 status (driver, 2026-12-02): CLOSED.** A leak-free grouped split exists
(`results/s19/grouped`, 6 007 / 751 / 751, zero group and zero cross-size crossings, per-element
train-only references) and every metric in §6.4 is computed by `tools/evaluate.py` with declared units and
denominators. Two limitations are recorded rather than fixed: the Li set contains 3 270 exact supercell
duplicate pairs (the old sequential split leaked 378 of them, 43 into its 751-frame test set), and the
grouped holdouts cannot reproduce the training variance at a 10 % holdout with intact families, so the
split guard refuses by default and the working split is marked `--allow-unrepresentative`.

**Reprioritisation (driver, 2026-12-02, owner instruction):** dataset work stops here. No further split
regimes, cards or audits until a force/stress improvement exists that needs a new measurement. The
immediate deliverable is a **fair three-model comparison** (APUF-Invariant, MatterSim M3GNet, CHGNet) on
the single common split `results/s19/grouped`, with matched budget (40 epochs, ≤1 500 steps/epoch, batch 8,
seed 42), matched parameter scale (80.6k / 75.6k / 72.7k), matched metric definitions (per-atom energy MAE,
force component MAE, 9-entry stress MAE in eV/Å³ and GPa) and the same fixed test file for all three.
Multi-seed work is required for any claim of an improvement; single-seed numbers may only be reported as
baselines with their seed named.

---

## 7. Phase 3 — diagnose and improve force/stress accuracy

**Priority:** P1. Use the current v0.7.2 model as the control.

The current result shows an energy advantage but a force/stress gap relative to MatterSim. Do not assume the gap is caused by insufficient descriptor order. Diagnose in this order.

### 7.1 Audit labels and derivative implementation first

1. Run the full stress convention audit.
2. Recompute force/stress finite differences on samples from train, validation, and test.
3. Verify that strain transforms positions and cell consistently.
4. Verify periodic edge completeness under strain.
5. Check stress MAE by volume, atom count, and stress magnitude.
6. Check whether a small number of outliers dominate MSE.

### 7.2 Measure task gradient balance

For separate energy, force, and stress losses, record:

\[
g_E=\|\nabla_\theta L_E\|_2,\quad
g_F=\|\nabla_\theta L_F\|_2,\quad
g_S=\|\nabla_\theta L_S\|_2.
\]

Also record pairwise cosine similarities, especially energy-force, energy-stress, and force-stress. Log per-layer gradient norms, clipping frequency, and gradient variance.

The stress loss conversion in v0.7.2 is important: converting eV/Å³ residuals to GPa before MSE changes the numerical loss scale by the square of 160.21766208. A coefficient of 0.1 in GPa² corresponds to approximately 2566.97 when expressed against eV²/Å⁶ residuals. This is a unit equivalence, not a guarantee of equal gradient influence across frameworks.

### 7.3 Controlled loss experiment matrix

Start from the exact v0.7.2 baseline. Change one factor at a time.

| Experiment | \(\lambda_E\) | \(\lambda_F\) | \(\lambda_S\) in GPa² | Purpose |
|---|---:|---:|---:|---|
| L0 | 1 | 1 | 0.1 | exact control |
| L1 | 1 | 1 | 0.05 | lower stress pressure |
| L2 | 1 | 1 | 0.2 | higher stress pressure |
| L3 | 1 | 2 | 0.1 | emphasize force |
| L4 | 1 | 3 | 0.1 | stronger force emphasis |
| L5 | 1 | 1 | 0.1 | gradient-balanced weighting, logged separately |

For L5, do not silently replace the baseline objective. Implement a documented adaptive weighting method as a separate experiment and preserve raw task losses.

Keep the same split, seeds, training budget, checkpoint policy, and model. Use at least seed 42 for screening; repeat the best two configurations over at least three seeds.

### 7.4 Stress sampling experiment

The v0.7.2 run used stress supervision on all labelled structures in each batch (`stress_per_batch=8` for batch size 8). Test:
- stress on all structures;
- stress on 4/8 structures;
- stress on 1/8 structures.

Compare not just wall time but validation stress, force, energy, gradient variance, and number of optimizer updates. Keep the total number of stress-labelled structures seen comparable when isolating sampling density.

### 7.5 Outlier-robustness experiment

Compare MSE baseline with Huber or another explicitly specified robust loss as a separate experiment. Never change the reported evaluation metric. Report residual distributions and per-structure error percentiles. Confirm that robust loss does not merely ignore physically important high-force configurations.

### Gate 3

A candidate advances only if:
- it improves force or stress on validation;
- it does not cause unacceptable regression in the other observables;
- gains reproduce across seeds;
- the test set remains unopened during selection;
- physical parity and finite-difference tests still pass.

---

## 8. Phase 4 — descriptor ablation and representation research

**Priority:** P1. This phase determines what makes APUF work.

### 8.1 Baseline feature inventory

The v0.7.2 default includes:
- LECER-style radial environment;
- element-blind radial Gaussian scalars;
- species-conditioned radial Gaussian shells;
- first-order direction Gram;
- traceless second-order Quadrupole Gram;
- low-rank center/neighbor angular species conditioning;
- sparse periodic edge list.

### 8.2 Mandatory ablation matrix

Use the same data split, model width, training budget, seeds, optimizer policy, and selection rule. Where removing a feature changes parameter count, report both raw and parameter-matched controls.

| ID | Variant | Question |
|---|---|---|
| A0 | Full v0.7.2 | control |
| A1 | no radial scalars | value of element-blind shell densities |
| A2 | no radial species | value of species-conditioned radial shells |
| A3 | no Quadrupole Gram | value of second-order angular moment |
| A4 | angular species rank = 0 | value of low-rank pair-species gate |
| A5 | first-order angular only | quantify first-moment cancellation |
| A6 | radial-only | quantify angular contribution |
| A7 | angular-only plus elemental baseline | quantify radial contribution |
| A8 | dense backend | reference and performance control |
| A9 | sparse backend | production path parity and speed |
| A10 | rank sweep | compression/accuracy curve |
| A11 | radial-channel sweep | radial resolution vs cost |
| A12 | cutoff sweep | locality/range sensitivity |

### 8.3 Rank and channel sweeps

Test low-rank dimensions around the current defaults, e.g. rank 2/4/8/16 where valid, angular species rank 0/2/4/8, and radial channels 4/6/8. Do not assume a larger rank is better.

For every sweep:
- report parameter count;
- training/inference time;
- peak memory;
- validation E/F/S;
- multi-seed variance for finalists;
- descriptor numerical conditioning and feature norms.

### 8.4 Information and degeneracy tests

Construct controlled local environments:
- same radial histogram, different angular arrangements;
- inversion-symmetric arrangements where first moments cancel;
- mirror-related chiral pairs;
- same pair distances but distinct many-body arrangement if constructible;
- varying coordination and species at fixed geometry.

Measure whether the descriptor distinguishes cases. If it cannot, record the equivalence class as a known representational limitation rather than trying to hide it with a benchmark.

### 8.5 Higher-order invariant research

Do not immediately add a third-order tensor branch. First write a proposal with:
- mathematical definition;
- transformation law under O(3) or SO(3);
- scalar contractions;
- parity behavior;
- computational and memory complexity;
- expected new information not present in G1/G2;
- Lean proof strategy;
- numerical reference implementation;
- ablation design.

Candidate directions include cross-contractions among first- and second-order moments, third-order moments, and carefully selected parity-odd pseudoscalar invariants. Any chirality-sensitive feature must state whether the intended symmetry group is O(3) or SO(3). Do not inadvertently break reflection invariance if the physical task requires it.

### Gate 4

Only add a new invariant family if a controlled test shows a reproducible accuracy/generalization gain at acceptable parameter, memory, and runtime cost, and the mathematical transformation behavior is specified.

---

## 9. Phase 5 — GPU performance and implementation optimization

**Priority:** P1 after reference correctness.

### 9.1 Establish a real RTX 4090 D benchmark

The archived training run establishes one training wall time, not a complete performance profile. Build a phase-level benchmark that measures:

1. dataset read and preprocessing;
2. neighbor graph build;
3. edge transfer/caching;
4. descriptor forward;
5. energy forward;
6. force autograd;
7. stress/strain autograd;
8. backward through force/stress (`create_graph=True`);
9. optimizer step;
10. validation;
11. end-to-end inference for E, E+F, E+F+S.

Use CUDA events or synchronized timers. Warm up sufficiently. Report median and p90/p95, not only one mean. Record peak allocated and reserved memory.

### 9.2 Required benchmark matrix

- atom counts: small, medium, large representative structures;
- neighbor density / directed edge count;
- batch size;
- dense vs sparse;
- graph build included vs cached;
- FP64 reference, FP32 baseline, and mixed precision candidates;
- energy-only, E+F, E+F+S;
- single structure and batched structures;
- cold start and warmed steady-state;
- fixed cell and changing cell.

### 9.3 Optimization order

1. Remove avoidable host synchronization and Python overhead.
2. Ensure edge list and image shifts are cached safely for fixed structures.
3. Profile scatter/index-add and segmented reduction costs.
4. Fuse radial basis and edge weighting only if profiling identifies them as bottlenecks.
5. Optimize Gram contractions and six-component Quadrupole accumulation.
6. Batch multiple structures efficiently.
7. Evaluate `torch.compile` only after stable eager parity.
8. Evaluate custom CUDA/Triton kernels only for measured hotspots.
9. Evaluate mixed precision only with force/stress parity, not energy-only parity.

### 9.4 Numerical acceptance for optimizations

For a fixed checkpoint and identical inputs, compare optimized path against reference:
- energy absolute/relative error;
- force MAE/max component error;
- stress MAE/max component error;
- parameter gradient parity where feasible;
- finite-difference parity;
- invariance tests.

Set tolerances per precision and publish them. FP16/BF16 may be unsuitable for some geometric derivatives; do not assume mixed precision is safe.

### 9.5 Performance claims

A performance claim must specify:
- exact GPU and driver;
- software versions;
- atom/edge count;
- precision and TF32;
- batch size;
- graph-build inclusion;
- warmup and timed iterations;
- E/F/S workload;
- peak memory;
- baseline and speedup.

A CPU-only sparse benchmark is not evidence of GPU acceleration. A cached-graph model timing is not end-to-end one-shot inference timing.

### Gate 5

Pass when at least one optimization improves a named workload reproducibly, with parity tests passing and full end-to-end timing reported. Keep the reference path available.

---

## 10. Phase 6 — Lean formalization roadmap

**Priority:** P1, continuous alongside implementation.

### 10.1 Current Lean scope

The supplied v0.7.0 tree contains 11 APUF modules plus the root import. The v0.7.2 theory specifically describes:
- abstract Gram invariance for first angular moments;
- abstract Frobenius-Gram invariance for Quadrupole moments;
- conditional low-rank and approximation bounds;
- a derivative contract whose definitions encode force/stress as derivatives but do not prove the neural implementation computes them.

The v0.7.2 theory explicitly says that Lean does not yet prove the full PyTorch tensor implementation, neighbor completeness, cutoff regularity, stress finite-difference consistency, training convergence, or DFT accuracy.

### 10.2 Formalization principles

- Pin Lean and mathlib versions.
- No `sorry`, `admit`, axioms, or unreviewed unsafe shortcuts in accepted theorem modules.
- Keep theorem assumptions explicit.
- Prefer concrete finite-dimensional 3D geometry before highly abstract generalization.
- Use names that distinguish specification-level results from implementation-linked results.
- Add a theorem-to-test traceability table.
- Run `lake build` in CI on every proof change.

### 10.3 Proof sequence

**L0 — build integrity**
- verify all modules compile under pinned Lean 4.19.0 / mathlib v4.19.0;
- capture exact build log;
- ensure root imports all intended modules.

**L1 — concrete vector geometry**
- define \(\mathbb R^3\) vectors and orthogonal matrix action;
- prove norm and dot-product preservation;
- prove normalized direction transformation for nonzero vectors.

**L2 — Quadrupole construction**
- define \(T(u)=uu^T-I/3\);
- prove symmetry;
- prove trace zero;
- prove conjugation transformation;
- prove Frobenius inner-product preservation under orthogonal conjugation.

**L3 — descriptor invariants**
- connect radial features to distance preservation;
- connect first moments and G1 to orthogonal transformations;
- connect Quadrupole moments and G2;
- formalize finite-sum neighbor permutation invariance;
- formalize invariance under edge-list reordering, with explicit edge correspondence assumptions.

**L4 — energy and observables**
- formalize atomic energy sum invariance;
- under differentiability and energy invariance assumptions, derive force transformation;
- formalize stress tensor transformation under the declared strain convention;
- keep periodic cell and fractional/Cartesian conventions explicit.

**L5 — cutoff and neighbor semantics**
- prove cosine cutoff value and first derivative vanish at cutoff;
- state that C2 continuity is not claimed;
- formalize a finite edge-list completeness contract as a predicate/assumption;
- avoid claiming that Lean proves ASE neighbor-list code correct unless the implementation is modeled.

**L6 — low-rank claims**
- prove parameter-count inequalities;
- state rank approximation theorems conditionally;
- separate feature approximation error from derivative error;
- do not infer force/stress error from energy-feature error without Jacobian/Hessian assumptions.

### 10.4 Lean/Python connection

For each theorem, create a paired executable test:
- theorem statement;
- Lean module and build status;
- Python function(s) it abstracts;
- numerical test;
- tolerances and counterexample coverage;
- remaining semantic gap.

This is a refinement/validation link, not a proof that arbitrary Python/CUDA code is formally verified.

### Gate 6

Pass when Lean CI builds from a clean checkout, theorem coverage is documented, and all new concrete theorems have corresponding numerical tests. “Lean verified” must always be qualified by the exact theorem scope.

---

## 11. Phase 7 — cross-element and universal generalization

**Priority:** P2. Do not begin broad claims before data and baseline protocol are sound.

### 11.1 Element support is not element competence

An embedding table accepting atomic numbers 1–118 only establishes index capacity. It does not show the model has seen or learned those elements, their oxidation states, bonding environments, or interactions.

For every release, publish:
- elements present in training;
- elements present in validation/test;
- supported atomic-number range;
- elements with fitted reference energies;
- elements with enough structural coverage;
- elements/compositions that are out of distribution.

### 11.2 Progressive dataset plan

Build the program in stages (if dont have data, you may drive mattersim or mace model to simulate the DFT to generate data):

**Stage A — single-element diversity**
- Li as the historical baseline;
- add selected elements with distinct bonding/structure types, e.g. C, Si, Cu, as datasets and DFT protocols permit;
- test phases, defects, surfaces, strain, and thermal disorder.

**Stage B — binary systems**
- choose systems with meaningful chemical diversity and reliable data;
- examples may include Li-Si, Li-O, Si-O, or other scientifically motivated pairs;
- ensure the dataset covers relevant compositions and local environments;
- hold out entire compositions and structure families.

**Stage C — ternary/multicomponent**
- evaluate whether factorized species interactions extrapolate to unseen combinations;
- test rare elements and chemically unusual coordination;
- report failure cases and uncertainty.

Do not mix inconsistent DFT functionals/pseudopotentials without either harmonization or explicit dataset-domain separation.

### 11.3 Elemental reference energy and composition handling

- Fit elemental/composition reference terms using training data only.
- Test rank/conditioning of the composition design matrix.
- Detect unidentifiable or absent elements.
- Define behavior for unseen species; do not silently assign a physically meaningful reference energy of zero.
- Separate composition baseline performance from local-environment learning.
- Evaluate energy errors after consistent reference alignment, while preserving physically meaningful absolute-energy conventions.

### 11.4 Generalization split matrix

For each multi-element dataset, include:
- random structure split (diagnostic only);
- structure-family grouped split;
- composition holdout;
- leave-one-element-out only when scientifically meaningful and the model can represent the element without training examples;
- leave-one-element-pair-out;
- temperature/volume OOD;
- defect/surface/interface OOD.

Report per-element and per-composition metrics; a low aggregate MAE can hide catastrophic errors on rare species.

### 11.5 Long-range physics and domain of validity

The current local fixed-cutoff architecture may not capture long-range Coulomb interactions, charge transfer, polarization, magnetism, or environment-dependent electronic effects adequately.

Before adding a long-range module:
1. identify a target physical regime and failure evidence;
2. choose the physical state variables required (charge, field, spin, etc.);
3. specify boundary conditions and energy conservation;
4. derive forces/stress from the augmented total energy;
5. add analytic/reference tests;
6. benchmark against a local-only control.

Do not add a generic long-range term merely to make the model sound more universal.

### Gate 7

Pass only when cross-element results are based on documented data provenance, composition/structure holdouts, per-element metrics, and a declared domain of validity. Universal performance remains a long-term objective, not a binary feature flag.

---

## 12. Phase 8 — MD, stability, and application validation

**Priority:** P2, required before recommending production simulation.

### Tasks

1. Build an ASE calculator interface with documented energy, forces, stress, units, and neighbor-cache lifecycle.
2. Verify energy/force/stress parity between direct model API and ASE calculator.
3. Run short NVE tests across several time steps and temperatures.
4. Track total-energy drift per atom per time and compare with numerical integration baseline.
5. Run NVT/NPT tests only after the corresponding stress and cell derivatives pass.
6. Test volume/temperature/coordination extrapolation.
7. Test atom insertion/removal, cell deformation, and periodic boundary wrapping.
8. Add an uncertainty or out-of-domain warning mechanism before broad deployment.
9. Compare predicted structural distributions and physical observables with reference simulations where available.

### Required MD reports

- integrator, timestep, thermostat/barostat;
- initial structure and velocity seed;
- temperature and pressure range;
- trajectory length;
- energy drift;
- maximum force and stress;
- neighbor-list rebuild counts;
- numerical failures and extrapolation warnings;
- reference comparison.

A stable short MD trajectory does not prove chemical accuracy or long-time reliability.

### Gate 8

Pass only for the specific system/thermodynamic domain tested. Do not generalize one Li NVE result to arbitrary materials or NPT conditions.

---

## 13. Phase 9 — release engineering and external reproducibility

**Priority:** P2, continuous.

### Release checklist

- [ ] clean source tree and pinned dependencies;
- [ ] version, README, changelog, and Lean package version agree;
- [ ] checkpoint config is self-describing;
- [ ] old checkpoint compatibility tested;
- [ ] one-command CPU smoke test;
- [ ] one-command GPU smoke test;
- [ ] Python unit tests pass;
- [ ] Lean build passes;
- [ ] dense/sparse parity passes;
- [ ] force/stress finite differences pass;
- [ ] dataset and model cards complete;
- [ ] benchmark command and raw results included;
- [ ] test split not used for model selection;
- [ ] known limitations and domain of validity explicit;
- [ ] artifact hashes recorded.

### Model card must state

- intended use;
- unsupported use;
- trained elements/compositions;
- data sources and DFT settings;
- energy/force/stress conventions;
- cutoff and neighbor semantics;
- architecture and parameter count;
- precision and hardware tested;
- benchmark splits and metrics;
- extrapolation limitations;
- long-range physics limitations;
- formal proof scope;
- MD validation scope.

---

## 14. Recommended milestone sequence

This sequence is a dependency order, not a calendar promise.

| Milestone | Scope | Exit evidence |
|---|---|---|
| M0 | Recover exact v0.7.2 baseline | source/checkpoint/data provenance; reproducible evaluation |
| M1 | Physics contract | geometry, symmetry, force/stress FD, label audit pass |
| M2 | Dataset protocol | immutable manifests, grouped split, baseline metrics |
| M3 | Force/stress diagnosis | gradient diagnostics and controlled loss experiments |
| M4 | Descriptor ablations | feature contribution and rank/channel curves |
| M5 | GPU performance | phase profiling, parity, measured target-GPU gains |
| M6 | Lean core | clean build, concrete theorem suite, theorem-test map |
| M7 | Multi-element pilot | binary dataset, composition holdouts, per-element report |
| M8 | MD validation | domain-specific stability and physical validation |
| M9 | Release candidate | reproducible package, model card, benchmark report |

Do not skip M0 or M1. Do not start M7 while label conventions and split provenance remain uncertain.

---

## 15. Experiment governance and statistical rules

### 15.1 Screening vs confirmation

- Screening runs may use one seed and reduced budgets.
- Confirmation runs use at least three seeds and the full declared budget.
- Final paper/release claims use frozen test evaluations and uncertainty estimates.
- Report all attempted configurations, not only winners.

### 15.2 Paired comparisons

When comparing two models, evaluate them on exactly the same structures and labels. Save per-structure predictions and compute paired error differences. Use bootstrap resampling at the independent group/trajectory level where possible, not blindly at the frame level if frames are correlated.

### 15.3 Early stopping and checkpoint selection

- Use validation only.
- State the selected metric and any normalization scales.
- APUF's normalized E/F/S score, MatterSim combined validation loss, and CHGNet best-energy rule are not equivalent.
- For future APUF-vs-baseline comparisons, add a harmonized selection protocol where feasible, while also reporting each framework's native best checkpoint separately.
- Never select a checkpoint by test MAE.

### 15.4 Compute budget fairness

Report both:
- equal data/structure exposure and optimizer updates;
- equal wall-clock budget, where relevant.

A model that sees more optimizer updates or structures is not directly comparable without qualification. Report training structures seen, updates, epochs, batch size, and early stopping.

### 15.5 Result status labels

Use exactly one:
- `PASS`: acceptance criterion met;
- `FAIL`: criterion not met;
- `BLOCKED`: required environment/data unavailable;
- `NOT_RUN`: not attempted;
- `INCONCLUSIVE`: evidence insufficient or statistically unstable.

Never convert `NOT_RUN` into `PASS` based on source inspection.

---

## 16. Concrete first 20 agent tasks

The agent should execute these in order. Do not combine them into one giant refactor.

### Sprint 0 — provenance and baseline

1. Inspect git status, branch, commit, VERSION, and package tree.
2. Locate exact v0.7.2 source used for the archived run.
3. Verify checkpoint config and state-dict shapes.
4. Locate exact train/valid/test split and manifest; verify hashes/frame IDs.
5. Load checkpoint and reproduce E/F/S test metrics.
6. Write `BASELINE.md` with unresolved differences.

### Sprint 1 — physics and tests

7. Run all current Python tests and record exact output.
8. Run Lean build in pinned Lean 4.19.0 environment.
9. Run data stress sign/unit audit.
10. Add float64 force finite-difference step sweep.
11. Add float64 strain/stress finite-difference step sweep.
12. Add triclinic and periodic self-image geometry tests.
13. Add dense/sparse randomized E/F/S parity tests.
14. Add rotation/reflection/permutation randomized tests.

### Sprint 2 — training diagnosis

15. Reproduce baseline training from scratch on the frozen split.
16. Log per-task gradient norms and gradient cosine similarities.
17. Generate validation residual breakdowns by atom count, volume, and stress magnitude.
18. Run L1/L2/L3 loss-weight screening with seed 42.
19. Repeat the best two configurations with seeds 123 and 2026.
20. Publish a short report and select the next phase based on evidence.

After task 20, continue to the feature ablation and GPU/Lean/generalization phases in this plan. The agent must not jump directly to higher-order features or a multi-element “universal” claim.

---

## 17. Definition of done for APUF v1.0

APUF v1.0 should not be defined as “the model has more features” or “the benchmark number is lower.” A defensible v1.0 requires:

1. **Specification:** versioned mathematical specification that exactly describes the released model and conventions.
2. **Conservative physics:** one energy; forces and stress derived consistently; numerical derivative checks pass.
3. **Geometry:** periodic neighbor graph correctness and symmetry properties validated.
4. **Representation:** low-rank and invariant claims precisely scoped; known degeneracies and parity behavior documented.
5. **Accuracy:** reproducible multi-seed results on Li and at least one additional scientifically meaningful dataset, with fair baselines.
6. **Generalization:** at least one non-random grouped/OOD evaluation; no universal claim beyond measured coverage.
7. **Efficiency:** measured GPU training and inference performance, with dense/reference parity and full timing disclosure.
8. **Formalization:** pinned Lean build and a meaningful theorem suite covering concrete mathematical properties; explicit boundary between theorem and code.
9. **MD:** stability and physical validation for declared supported domains.
10. **Reproducibility:** clean install, commands, hashes, configs, model card, and release artifacts.

If one of these is not complete, state it as a known limitation rather than weakening the definition.

---

## 18. Agent handoff prompt

Use the following instruction when assigning work to a coding/research agent:

> You are developing APUF according to `PLAN.md`. Treat the supplied v0.7.2 mathematical theory and archived benchmark as the scientific baseline, and treat the v0.7.0 source archive only as a historical code reference until the exact v0.7.2 source is recovered. Do not assume version equivalence.
>
> Work only on the current phase and its gate. First inspect repository state, relevant source, tests, and existing results. State the baseline commit, intended change, files to modify, and acceptance tests before editing. Make the smallest reversible change. Preserve a correct reference implementation. Add tests before or with implementation. Run focused tests, the relevant full Python suite, Lean build if proofs are touched, and numerical parity/finite-difference tests if geometry, energy, force, stress, or precision is touched.
>
> Do not tune on test data. Do not invent metrics, provenance, hardware results, theorem coverage, or universal claims. Save complete configs, data hashes, logs, checkpoint identity, metrics, and environment details. Distinguish PASS, FAIL, BLOCKED, NOT_RUN, and INCONCLUSIVE. If a required source, dataset, dependency, or hardware is missing, stop and report the blocker instead of silently substituting another version.
>
> At the end, update `STATUS.md`, `DECISIONS.md` if needed, and the evidence ledger. Report exactly: what changed, why, tests run, results, skipped tests, remaining risks, and the next smallest task. Do not proceed past a failed gate.

---

## 19. Final strategic guidance

APUF's distinctive identity should remain the combination of:

- compact low-rank radial and angular invariant representations;
- a single conservative scalar energy;
- forces and stress obtained from that energy;
- efficient sparse periodic geometry;
- explicit mathematical assumptions and Lean proofs;
- empirical validation across increasingly difficult chemistry.

The strongest current result is the v0.7.2 Li energy MAE. The most important current weaknesses are force/stress accuracy relative to MatterSim, one-seed/one-trajectory evidence, limited cross-element validation, incomplete GPU phase profiling, and the gap between abstract Lean theorems and concrete executable code.

The correct next move is therefore **baseline provenance → physics contract → multi-seed diagnosis → controlled descriptor ablation → measured GPU optimization → concrete Lean proofs → multi-element holdouts → MD validation**.

This order reduces the risk of spending engineering effort on a more complex model when the true limiting factor may instead be labels, derivatives, task balance, data coverage, or implementation details.

## 20. Stage s24 outcome (2026-12-04) — Phase 3 targets met

All three accuracy targets of §7 are met on a three-seed sealed-test band, and the throughput goal moved in
the opposite direction from where it started: APUF is now faster than the comparator it was 2.21 × slower
than.

**Final model configuration** (differs from v0.7.2 in exactly two archived knobs):

| setting | v0.7.2 | final |
|---|---|---|
| `--radial-channels` | 4 | **12** |
| `--lambda-stress` (GPa) | 0.1 | **8e-4** |
| everything else | — | unchanged (rank 8, hidden 64, cutoff 5.0, decay 2.0, sparse backend, skin 0.5) |

**Sealed test, three seeds, `eval-ckpt` on the saved checkpoint, normalised by the frozen denominators:**

| metric | target | final mean | sd | MatterSim mean | ratio |
|---|---:|---:|---:|---:|---:|
| energy | ≤ 6.75 % | **5.27 %** | 0.67 | 10.08 % | 1.91 × better |
| force | ≤ 13.1 % | **8.64 %** | 0.08 | 13.02 % | 1.51 × better |
| stress | ≤ 4.83 % | **4.41 %** | 0.14 | 4.84 % | 1.10 × better |

Parameters: 98 161 total, ~10⁴ active on one element, against MatterSim's 75 593 (≈7 × 10⁴ active). Cost of the
change over v0.7.2: +22 % in the per-element tables, no measurable epoch time (21.2 s vs 21.6 s).

**Throughput.** Training step 23.0 → 177.8 structures/s (7.5 ×) and full 40-epoch protocol 3 063 s → 843 s
(3.6 ×), from three changes that provably do not alter the output: persistent tensor cache, host-side volume
guard, opt-in batched frame path. The batched path reproduces the looped model to every printed digit at
protocol scale; it stays opt-in so v0.7.2 remains bit-reproducible.

**Mechanism, in the order it was established.** Gradient shares were 1.4 / 0.6 / 98.0 % because a GPa stress
residual enters the squared loss 160.2² ≈ 25 700 × the same residual in eV/Å³ — so force was starved by a unit
convention, not by the descriptor. Correcting the weight fixed force to parity. The residual stress gap then
proved to be a *volumetric* error (hydrostatic part = 89 % of squared error, diagonal components 7.3 × the
shear), and it was closed by radial resolution plus a heavier stress weight **together**: at radial 4 the
weight alone stalls (6.91 % → 6.08 %), and at λ 2e-4 the resolution alone stalls (6.91 % → 5.30 %). Neither
lever reaches the target alone.

**Ruled out along the way, each with a measurement:** descriptor width (16 × arithmetic, −6 % throughput, no
accuracy effect), envelope decay 2.0 → 4.0 Å (inside seed noise), low-rank rank 8 → 12 (energy only, for 40 %
more parameters), an explicit volume basis a·v + b/v + c in the energy (null; training drove the coefficients
to 900 × below what the residual fit demanded), and a constant or volume-linear pressure correction (worth
3 % of MAE, not the 21 % of rms I first reported).

**Open items, in priority order.** (1) The checkpoint-selection rule: valid energy carries half the selection
weight, has a large seed sd, and the saved checkpoint is not the epoch the training log's composite score
picks — two different "best" models exist depending on which you read. (2) The cross-model objective
calibration is still unbuilt: `results/s24/` does not exist, so the published three-model table has not been
regenerated under a matched criterion, and CHGNet is still one seed. (3) Validation batching: the eval loop is
now 65 % of epoch time. (4) The stress label probe cannot be applied to this dataset — there are no
near-duplicate frames in the stiff tail, so label quality remains unexamined rather than exonerated.
