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

A directed edge from centre i to neighbour image (j, S) has displacement rᵢ − (rⱼ + S H) for a row-vector cell H. Both ASE and NumPy graphs use the strict list radius cutoff + skin. The model masks edges at and beyond the physical cutoff. On assertion failure, the tests report the seed and append the geometry to `results/test_failures/<test>-<seed>.extxyz`. The frame metadata retains float64 positions for separations below the precision of the printed position columns.

The graph oracle enumerates images using reciprocal-cell column norms and the fractional span of the positions. Integer relabelling tests shift signs. A separate trajectory takes an atom across the first face in small physical steps, wraps its coordinates, and compares the across-face energy and force changes with adjacent same-side steps. Under fixed-fraction strain, d′ = d (I + ε) checks the row-vector convention. Independent brute-force edge rows and fractional-coordinate vectors check both the original and deformed cells. The cache fixture moves a pair from r꜀ + 0.05 Å to r꜀ − 0.05 Å within the allowed displacement, verifies the physical edge-set change and compares the cached and fresh energies. Forty structures with 2–6 atoms compare the full dense descriptor with sparse E/F/σ from each builder.

Five seeded models exercise translation, rotation, reflection, atom order and edge order. An orthogonal Q maps row-vector forces to F Qᵀ and stress to QσQᵀ. A unimodular shear at fixed Cartesian positions gives H′ = U H and S′ = S U⁻¹. The test verifies that S U gives a different edge set. A left-handed shear also exercises the absolute cell volume in stress normalization with a nonzero reference stress.

**Coincident atoms.** Both model paths use u = dr/max(d, 10⁻⁸ Å). At 10⁻⁶ Å the direction is fully resolved. Inside the clamp, u shrinks continuously to zero. At coincidence the dipole contribution vanishes and the quadrupole retains its isotropic subtraction. Angular derivatives can scale as 1/max(d, 10⁻⁸ Å). The norm uses a zero gradient at coincidence. Energy has a common two-sided limit, while finite forces can be large. This is a numerical contract and gives no short-range accuracy guarantee.

The controlled three-atom probe reads one squared dipole moment with a fixed neighbour at +1 Å and another at signed x. Its energy is [w(1) + w(|x|) x/max(|x|, 10⁻⁸)]² with w(d) = exp(−(d−1)²/2) (1 + cos(πd/3))/4. At x = ±10⁻³ and ±10⁻⁶ Å the moving atom's force magnitude must be below 2 eV/Å. At x = 0 its predicted magnitude is 2w(1)w(0)/10⁻⁸ ≈ 2.27 × 10⁷ eV/Å (relative tolerance 10⁻¹⁰). The opposite-direction energies differ by more than 0.4 eV at ±10⁻⁶ Å and each lies within 3 × 10⁻⁵ eV of E(0) at ±10⁻¹² Å. Both paths print their measurements.

**Cutoff.** The two-atom probe uses SiLU(x) − SiLU(−x) = x in the production radial readout to select one Gaussian density. At r꜀ = 4 Å the two directed edges give E(r) = A(r)c(r), with A(r) = 2 exp(−(r − 2r꜀/3)² / (2(r꜀/3)²)) eV and cosine envelope c. The probe's isolated-atom energy is zero. Both edges stay in the graph throughout the sweep. The analytic right-minus-left curvature jump is −π²A(r꜀)/(2r꜀²) = **−0.3741386043 eV/Å²**. This C1 cutoff generally has a curvature jump. Phonon accuracy, force/stress finite-difference validation across structures and label conventions are outside this stage.

| Review item and quantity | Acceptance tolerance | Basis |
|---|---|---|
| 1. Invariant energy | Absolute 10⁻¹² eV | Driver rotation and translation on five seeded four-atom structures gave max ΔE = 0 at energies around 2.3 eV. A ratio to zero is undefined. |
| 2. Transformed force and stress | Absolute 10⁻¹¹ eV/Å and 10⁻¹² eV/Å³ | Measured maxima were 6.3 × 10⁻¹⁸ and 3.0 × 10⁻²¹ respectively on the same structures. The budgets exceed these by 1.6 × 10⁶ and 3.3 × 10⁸, respectively. All invariance comparisons use zero relative tolerance. |
| 1–2. Dense/sparse parity | Absolute and relative 10⁻¹⁰ for E, 2 × 10⁻⁹ for F and σ | Separate v0.7.0 regression thresholds cover distinct dense contractions and sparse indexed sums. Absolute units are eV, eV/Å and eV/Å³. The rotation measurements characterize a different comparison. |
| 3. Edge vectors and topology | Absolute 10⁻¹² Å, exact integer rows | Regression guard for row-vector strain and the independent fractional-coordinate calculation on cells of a few Å. |
| 4. det(Q) | 12 decimal places | Checks the test harness orientation after float64 QR. |
| 5. Float32 membership | Geometry-specific distance bound B, exact edge sets | Production IEEE float32 bound uses an 8u component allowance, u = 2⁻²⁴. At coordinates near 2¹⁶ Å the two directed images of an oblique pair lie in the ±B buffer. Float64 excludes both at r꜀ + 0.001 Å, float32 includes both at r꜀, and the precision-safe skin recovers both. A separate interior pair remains represented. |
| 6. Cutoff energy and force | Energy relative 10⁻⁶ inside. Force magnitude ≤ 1.1 π²A(r꜀)δ/(2r꜀²). Both exactly zero at and outside. | The energy oracle uses sin²(πδ/(2r꜀)) at δ = 10⁻², 10⁻³, 10⁻⁴ Å. Cancellation in the model's cos + 1 gives relative precision of order 7 × 10⁻⁸ at the smallest δ. The force limit uses the leading interior curvature at δ = 10⁻³ and 10⁻⁶ Å. |
| 7. One-sided slope difference | (h²/3) abs(3A′c″) at r꜀, about 2.80604 × 10⁻⁷ and 7.01510 × 10⁻⁸ eV/Å | Leading three-point stencil term at h = 10⁻³ and 5 × 10⁻⁴ Å for this Gaussian amplitude. The exterior slope is exactly zero. |
| 8. Right-minus-left curvature | Absolute 3 × 10⁻⁷ per stencil and 10⁻⁸ after Richardson extrapolation, in eV/Å² | The driver measured interior curvatures 0.37413882 and 0.374138658, with zero exterior curvature at both steps. (4J(h/2) − J(h))/3 gives −0.374138604 from those rounded measurements. The four-point stencil roundoff scale 12 ε A(r꜀)/h² is of order 10⁻⁸ eV/Å² at the fine step because cosine cancellation operates on the amplitude scale. |

The reviewed revision (8795794) ran 20 contract tests in 3.4 s and 126 tests in the full suite. Those timings precede the review fixes.
