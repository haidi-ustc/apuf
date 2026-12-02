# v0.7.2 baseline metric contract

Each frame has total energy E in eV, atom count N, forces in eV/Å and tensile-positive symmetric stress in eV/Å³. Δ denotes prediction minus reference. Compute each row separately on each explicit split.

| Quantity | Aggregation |
|---|---|
| Energy MAE (eV/atom) | Average of abs(ΔE)/N, one vote per frame. |
| Force MAE (eV/Å) | Sum abs(ΔF) over all atoms and x, y, z, divided by 3 × total atoms. |
| Stress MAE (eV/Å³) | Assuming symmetric prediction and reference tensors, sum absolute errors from the upper triangle including the diagonal (xx, xy, xz, yy, yz, zz), divided by 6 × labelled frames. Each independent component counts once. |
| Stress MAE, nine entries, trainer/selection definition (eV/Å³) | Sum absolute errors for the full symmetric 3 × 3 tensor, divided by 9 × labelled frames. Each off-diagonal pair contributes twice. The trainer uses this value for validation and checkpoint selection. |
| Stress MAE (GPa) | Multiply the corresponding eV/Å³ MAE by 160.21766208. |
| Constant energy MAE (eV/atom) | Fit c = mean over **training frames** of E/N. Predict that same c on every split. Report mean over **evaluation frames** of abs(E/N − c). Each frame has equal weight in both means. |

On the archived test split, component-weighted force MAE is 0.0203189 eV/Å. Six-component stress MAE is 0.000964964 eV/Å³ (0.154604 GPa). The nine-entry trainer/selection definition gives 0.000756946 eV/Å³ (0.121276 GPa), recorded in the `archived_stress_` fields. [Measured split results](../reports/reproduction_metrics.json)

For this run, energy, force and nine-entry stress use float32 residuals and float32 sums and division. The six-component reduction sums the selected float32 absolute residuals in float64 within and across frames. The GPa conversion uses the trainer’s `GPA_PER_EV_A3 = 160.21766208`, corresponding to 1 eV = 1.6021766208 × 10⁻¹⁹ J and 1 Å³ = 10⁻³⁰ m³. Conversion and constant-predictor arithmetic use Python floats, with `math.fsum` for constant fitting and scoring. Float32 rounding and summation order can affect the seventh significant digit across evaluations. [Trainer](../train_apuf.py) · [Evaluator](../tools/reproduce_v072_baseline.py)

The trainer selects the first minimum validation score. With default scales it computes (E/0.1 + F/0.1 + S/0.02)/3 using the energy, force and nine-entry stress MAEs in eV/atom, eV/Å and eV/Å³. If validation has no usable stress, it computes (E/0.1 + F/0.1)/2. The CLI score scales supply the denominators. Only a strictly lower score replaces the checkpoint, so an exact tie retains the earlier epoch.

The constant follows `constant_predictor_mae` in `benchmarks/compare_mattersim_scratch.py`. The training mean of E/N is −1.7065599113153924 eV/atom. Its test MAE is 0.1102001065214093 eV/atom, reproducing the archived constant baseline (**PASS**). Fitting on the test split’s own mean yields 0.10318975198221354 eV/atom, which accounts for the driver’s earlier diagnostic. The JSON retains that optimistic diagnostic under `eval_mean_diagnostic_mae_eV_atom`. [Measured split results](../reports/reproduction_metrics.json)

## Periodic geometry, descriptor invariance and cutoff regularity (stage s15)

A directed edge from centre i to neighbour image (j, S) has displacement rᵢ − (rⱼ + S H) for a row-vector cell H. Both ASE and NumPy graphs use the strict list radius cutoff + skin. The model masks edges at and beyond the physical cutoff. On assertion failure, the tests report the seed and write the current failure’s frames together, replacing any previous dump at `results/test_failures/<test>-<seed>.extxyz`. The frame metadata retains float64 positions for separations below the precision of the printed position columns.

The graph oracle enumerates images using reciprocal-cell column norms and the fractional span of the positions. Moving one atom by ±1 lattice vector puts it in a different image cell. The NumPy builder must restore the signed shifts and match the ASE and brute-force edge rows. A separate trajectory takes an atom across the first face in small physical steps, wraps its coordinates, and compares the across-face energy and force changes with adjacent same-side steps. Under fixed-fraction strain, brute-force image enumeration checks the full ASE edge rows before and after deformation. The vector identity d′ = d (I + ε) is a harness check for row-vector orientation. The cache fixture moves a pair from r꜀ + 0.05 Å to r꜀ − 0.05 Å within the allowed displacement, verifies the physical edge-set change and compares the cached and fresh energies. Forty structures with 2–6 atoms compare the full dense descriptor with sparse E/F/σ from each builder.

Five seeded models exercise translation, rotation, reflection, atom order and edge order. An orthogonal Q maps row-vector forces to F Qᵀ and stress to QσQᵀ. A unimodular shear at fixed Cartesian positions gives H′ = U H and S′ = S U⁻¹. The test verifies that S U gives a different edge set. A left-handed shear also exercises the absolute cell volume in stress normalization with a nonzero reference stress.

**Coincident atoms.** Both model paths use u = dr/max(d, 10⁻⁸ Å). At 10⁻⁶ Å the direction is fully resolved. Inside the clamp, u shrinks continuously to zero. At coincidence the dipole contribution vanishes and the quadrupole retains its isotropic subtraction. Angular derivatives can scale as 1/max(d, 10⁻⁸ Å). The norm uses a zero gradient at coincidence. Energy has a common two-sided limit, while finite forces can be large. This is a numerical contract and gives no short-range accuracy guarantee.

The controlled three-atom probe reads one squared dipole moment with a fixed neighbour at +1 Å and another at signed x. Its energy is [w(1) + w(|x|) x/max(|x|, 10⁻⁸)]² with w(d) = exp(−(d−1)²/2) (1 + cos(πd/3))/4. At x = ±10⁻³ and ±10⁻⁶ Å the moving atom's force magnitude must be below 2 eV/Å. At x = 0 its predicted magnitude is 2w(1)w(0)/10⁻⁸ ≈ 2.27 × 10⁷ eV/Å (relative tolerance 10⁻¹⁰). The opposite-direction energies differ by more than 0.4 eV at ±10⁻⁶ Å and each lies within 3 × 10⁻⁵ eV of E(0) at ±10⁻¹² Å. Both paths print their measurements.

For an isolated pair with a quadratic dipole Gram readout, the radial force is discontinuous at d = 10⁻⁸ Å. Inside the clamp, u is proportional to d and the pair energy is quadratic to leading order, so the force magnitude grows linearly towards the clamp. Outside, only the smooth radial weight contributes to the radial derivative. The two-atom probe checks this rise at 5 × 10⁻⁹ and 9.99 × 10⁻⁹ Å and the drop at 1.001 × 10⁻⁸ Å. Its predicted force drops from about 9.2 × 10⁶ to 0.092 eV/Å. The jump size depends on the readout and environment.

**Cutoff.** The two-atom probe uses SiLU(x) − SiLU(−x) = x in the production radial readout to select one Gaussian density. At r꜀ = 4 Å the two directed edges give E(r) = A(r)c(r), with A(r) = 2 exp(−(r − 2r꜀/3)² / (2(r꜀/3)²)) eV and cosine envelope c. The probe's isolated-atom energy is zero. Both edges stay in the graph throughout the sweep. The analytic right-minus-left curvature jump is −π²A(r꜀)/(2r꜀²) = **−0.3741386043 eV/Å²**. This C1 cutoff generally has a curvature jump. Phonon accuracy, force/stress finite-difference validation across structures and label conventions are outside this stage.

| Review item and quantity | Acceptance tolerance | Basis |
|---|---|---|
| 1. Invariant energy | Absolute 10⁻¹² eV | Driver rotation and translation on five seeded four-atom structures gave max ΔE = 0 at energies around 2.3 eV. A ratio to zero is undefined. |
| 2. Transformed force and stress | Absolute 10⁻¹¹ eV/Å and 10⁻¹² eV/Å³ | Measured maxima were 6.3 × 10⁻¹⁸ and 3.0 × 10⁻²¹ respectively on the same structures. The budgets exceed these by 1.6 × 10⁶ and 3.3 × 10⁸, respectively. All invariance comparisons use zero relative tolerance. |
| 1–2. Dense/sparse parity | Absolute and relative 10⁻¹⁰ for E, 2 × 10⁻⁹ for F and σ | Separate v0.7.0 regression thresholds cover distinct dense contractions and sparse indexed sums. Absolute units are eV, eV/Å and eV/Å³. The rotation measurements characterize a different comparison. |
| 3. Edge vectors and topology | Absolute 10⁻¹² Å, exact integer rows | Row-vector orientation guard on cells of a few Å. Brute-force enumeration independently checks topology. |
| 4. det(Q) | 12 decimal places | Checks the test harness orientation after float64 QR. |
| 5. Float32 membership | Geometry-specific distance bound B, exact edge sets | Production IEEE float32 bound uses an 8u component allowance, u = 2⁻²⁴. At coordinates near 2¹⁶ Å the two directed images of an oblique pair lie in the ±B buffer. Float64 excludes both at r꜀ + 0.001 Å, float32 includes both at r꜀, and the precision-safe skin recovers both. A separate interior pair remains represented. |
| 6. Cutoff energy and force | Energy relative 10⁻⁶ inside. Force magnitude ≤ 1.1 π²A(r꜀)δ/(2r꜀²). Both exactly zero at and outside. | The energy oracle uses sin²(πδ/(2r꜀)) at δ = 10⁻², 10⁻³, 10⁻⁴ Å. Cancellation in the model's cos + 1 gives relative precision of order 7 × 10⁻⁸ at the smallest δ. The force limit uses the leading interior curvature at δ = 10⁻³ and 10⁻⁶ Å. |
| 7. One-sided slope difference | Current test uses (h²/3) abs(3A′c″) at r꜀, about 2.80604 × 10⁻⁷ and 7.01510 × 10⁻⁸ eV/Å | These are the leading three-point stencil errors at h = 10⁻³ and 5 × 10⁻⁴ Å. The reviewed budgets of 1.05 times these values (2.94634 × 10⁻⁷ and 7.36585 × 10⁻⁸ eV/Å) allow for higher-order terms and reduction order. The exterior slope is exactly zero. |
| 8. Right-minus-left curvature | Current test uses absolute 3 × 10⁻⁷ per stencil and 10⁻⁸ after Richardson extrapolation, in eV/Å² | Substitution of the analytic pair curve in the one-sided stencils gives truncation errors of 2.16 × 10⁻⁷ and 5.34 × 10⁻⁸ eV/Å². Both fit the per-stencil budget. The driver measured −0.374138604 eV/Å² after extrapolation. At the fine step, the roundoff estimate 12 ε A(r꜀)/h² is 1.3 × 10⁻⁸ eV/Å². The Richardson fine-step coefficient 4/3 raises that contribution to 1.7 × 10⁻⁸ eV/Å², motivating the reviewed budget of 5 × 10⁻⁸ eV/Å². |

The driver reported 23 contract tests and 129 full-suite tests (55.5 s for the full suite) at fe6828e, before the final cleanup.

## Energy, force and stress derivatives (§5.4)

For row-vector positions and cell, apply the same deformation on the right to both. This holds fractional coordinates fixed. Along a symmetric strain direction B the slope at zero is dE/dh = V Σᵢⱼ σᵢⱼ Bᵢⱼ. For an engineering shear parameter, put ½ in each of the two off-diagonal entries of B. For B = I the slope is V tr(σ). Since dV/dh = 3V at zero, dE/dV = tr(σ)/3.

At a stable reference volume V₀, a quadratic energy with positive curvature gives **negative tensile-positive stress under compression** and positive stress under expansion. Pressure p = −tr(σ)/3 has the opposite signs. An untrained potential has no prescribed equilibrium volume or curvature. The sign test uses an analytic spring at 0.99 V₀ and 1.01 V₀. A separate concave calibration at the same volumes gives positive stress on compression and negative stress on expansion, as required by its reversed energy slopes.

The derivative test holds the neighbour list and lattice-image indices fixed over each central-difference sweep. It checks clearance from the physical cutoff over the perturbations. A change of edge membership would bring the cutoff into an otherwise smooth stencil. Translation invariance implies zero total force in the periodic cell. For the torque test an isolated cluster has a well-defined set of lever arms. Rotating a periodic system also rotates its cell, and changing the wrapped image of an atom changes rᵢ × Fᵢ.

| Quantity compared with autograd | Central steps h | Observed curve in the driver log | Absolute tolerance at each h |
|---|---|---|---|
| Every Cartesian force Fᵢₐ | 10⁻², 10⁻³, 10⁻⁴, 10⁻⁵ Å | `F` rows, one curve per component | T(h), s = −1, in eV/Å |
| Six stress entries (xx, yy, zz, yz, xz, xy) | Same four steps, dimensionless strain | `sigma_` rows | T(h), s = V, in eV/Å³ |
| tr(σ) under dilation and 2σₓᵧ under volume-preserving pure shear | Same four steps, dimensionless strain | `hydrostatic` and `pure_shear_xy` rows | T(h), s = V, in eV/Å³ |
| tr(σ)/3 against dE/dV at V ± h | Same four steps in Å³ | `dE_dV` rows | T(h), s = 1, in eV/Å³ |

Each log row records the FD value D(h) = (E₊ − E₋)/(2hs), its absolute error against autograd and its tolerance. Central differences have leading truncation error c h². The measured difference between neighbouring stencils gives t(h) = |D(10h) − D(h)|/99 at the finer step and 100|D(h) − D(h/10)|/99 at the coarsest step. The test allows T(h) = 4 t(h) + 32 ε₆₄ max(1 eV, |E₊|, |E₋|)/(|s|h). The first allowance covers higher-order terms. The second covers energy-evaluation roundoff amplified by subtraction and division. The tightest tolerance is selected from the energy data alone and every step must pass. The driver log supplies the observed curves, crossover (if visible) and numerical tolerances for the seeded structures.

Stress symmetry is exact by construction because the wrapper symmetrizes both the strain and its derivative. The test checks elementwise equality. The unit test converts 1 eV = 1.602176634 × 10⁻¹⁹ J and 1 Å = 10⁻¹⁰ m to GPa. The historical trainer constant agrees within a relative tolerance of 10⁻⁸. A known nonzero stress residual also exercises the trainer metric and the comparison report.

The periodic net-force check combines the measured sum of per-atom dense/sparse force differences with the float64 summation allowance γₘ Σᵢ ‖Fᵢ‖, where γₘ = mε₆₄/(1 − mε₆₄) and m counts the directed skin edges plus atoms. The cluster torque allowance is 128 ε₆₄ Σᵢ ‖rᵢ − r̄‖ ‖Fᵢ‖. The suite prints both residuals and their budgets.

## Input-label contract (§5.5)

The Li training interface consumes total energy in eV, per-atom Cartesian forces in eV/Å, and symmetric tensile-positive stress in eV/Å³. Its extxyz headers use `energy` and `free_energy`, `stress`, `Lattice` and `pbc`. The `Properties` descriptor places `forces` on the same atom rows as `species` and `pos`. Reading that layout establishes how the loader associates rows. Establishing that the producer attached each force to the intended atom requires independent correspondence evidence.

The audit reports both energy interpretations, the implied per-atom spread, and the evidence for the selected normalization. Magnitude is a sanity check whose interpretation depends on the energy zero and chemistry. An absolute unit needs a unit declaration or other calibration evidence. Frame records retain the signed cell determinant, atom count, PBC flags, label presence and force/stress diagnostics.

An explicit source can declare `energy_unit`, `energy_normalization`, `force_unit`, `stress_unit` and `stress_sign` in the frame header. The audit checks a stored `stress_voigt` against the tensor using `stress_voigt_order` and `stress_shear_factor` when supplied. The factor is stored Voigt shear divided by physical matrix shear. The Li example’s `magmoms` column permits a readback comparison. Repeated magnetic moments cannot discriminate permutations among atoms with the same value. Separate atom and force identifiers can provide that correspondence.

For stress, compare the raw tensor with ASE’s reconstruction **before** trusting a symmetric Voigt representation. The extxyz `stress` matrix is serialized in Fortran order (xx, yx, zx, xy, yy, zy, xz, yz, zz). ASE uses (xx, yy, zz, yz, xz, xy) and stores physical shear stress once in each six-vector entry. Each off-diagonal appears twice in the full matrix. An independently stored six-list with distinguishable shears can expose a permutation or a factor of two. Forming a six-list from a nine-entry label and expanding it again only checks reader arithmetic. A symmetric tensor cannot distinguish a transpose of its serialization.

Within each exact composition, the audit fits E(V) and compares dE/dV with the stored tr(σ)/3. The slope interpretations below assume total energy in eV and volume in Å³.

| Fitted slope | Interpretation |
|---|---|
| Near +1 or −1 | Tensile-positive or compressive-positive stress in eV/Å³, respectively. |
| Magnitude near 160 or 1602 | GPa or kBar, respectively. The slope sign gives the convention. |
| Magnitude on the scale of the cell volume | Candidate virial in eV. Repeat the fit after dividing each stored tensor by its own volume. |

A composition may vote on the hydrostatic convention only with **at least 30 usable frames**, **(Vmax − Vmin)/mean(V) ≥ 0.01**, and **|r| ≥ 0.8**. The report prints all three measurements and the fitted slope for each group. The shared slope classifier allows 35% relative deviation around the recognized unit scales. For example, the driver measured a slope of 1.0413 with r = 0.9694 in the 16-atom test group. The 11-frame Li8 group falls below the count threshold. The Li12 group’s |r| = 0.22 falls below the correlation threshold.

The JSON and Markdown report verdicts separately for energy unit and normalization, force unit, stress unit and sign, tensor layout, shear factor and cell handedness.

| Verdict | Evidence required | Gate effect |
|---|---|---|
| `resolved` | A declaration agrees with a numerical check. Each field records the declared value and its measurement. | Counts as corroboration. |
| `contradicted` | Measured values or a conflicting stored label disagree with the declaration. | Veto, even if other groups agree. |
| `undeclared` | The field lacks an applicable declaration and the available data cannot establish it. | Veto. |
| `insufficient` | The measurement cannot distinguish the alternatives, or a composition fails an eligibility threshold. | The group abstains. It can inherit the same source’s corroborated declaration without voting. If all groups abstain, the field still lacks corroboration. |

The E/V fit checks the energy and stress scales jointly. At fixed composition, switching between total energy and energy per atom changes the slope by the atom count. The audit also compares both interpretations with an applicable per-atom energy range. For force units it reports the numerical force scale and ASE readback. An independent energy change along an atomic displacement would be needed to calibrate the producer’s force scale directly. For a symmetric nine-entry stress, comparing raw values to ASE checks shear packing. Upstream shear calibration requires independent data.

For the full Li trajectory, pass `--declaration reports/li_label_declaration.json` to `tools/audit_labels.py`. The audit checks the declaration’s `source_sha256` against the input bytes. A split-directory audit reads the local `dataset_manifest.json` units block and verifies member digests or reconstructs the source digest from indexed frames. The archived Li splits can also be identified by their recorded source and member digests. The report retains declaration provenance and limits. Exit 0 requires corroborated fields and valid data, 2 indicates outstanding convention or data findings, and 1 indicates an input, digest or file error.

Pass `--audit-json OUT.json` to `tools/prepare_dataset.py` to attach the audit for that source. The manifest records the declaration ID and digest, source digest, digest of the audit JSON bytes, per-field verdicts with measurements, conversion metadata, and split member digests. Earlier manifests without `label_audit` still load.
