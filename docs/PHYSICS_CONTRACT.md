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

The CPU contract tests use seeded ASE structures and report the seed, Cartesian positions, cell, PBC, atomic numbers and cutoff with each failing case. Sparse graphs use row-vector cells. For each directed edge from centre i to neighbour image (j, S), the model evaluates d = rᵢ − (rⱼ + S H). The graph uses the strict list radius cutoff + skin. The model masks edges at and beyond the physical cutoff.

The geometry tests compare ASE and NumPy edge sets with explicit float64 image enumeration for orthogonal, skew and partially periodic cells. Image ranges in the oracle use reciprocal-cell column norms and the fractional span of the input positions. The tests distinguish images of the same pair, include nonzero self-images, exclude the zero-shift self-edge and check multiplicity. Wrapping and fixed-fraction strain exercise shift signs, signed vectors and cache invalidation. The cache energy comparison uses the current coordinates for both cached and fresh graphs. Forty structures with 2–6 atoms exercise dense/sparse energy, force and stress with all descriptor channels active (hidden 8, rank 2, two radial channels).

Five seeded models and periodic structures exercise translation, rotations, reflections, atom order and edge order. For row coordinates, an orthogonal Q rotates positions and forces by right multiplication with Qᵀ and maps stress to QσQᵀ. A unimodular basis change H′ = U H preserves the physical structure with f′ = f U⁻¹ and S′ = S U⁻¹. Holding arbitrary numerical fractions fixed would deform the structure. A separate axis-swap case keeps fractions fixed on the plane fₓ = fᵧ. Distinct atoms separated by 10⁻⁶ Å or coincident remain neighbours. The implementation clamps angular denominators at 10⁻⁸ Å and uses the norm's zero gradient at coincidence. The tests require finite energy, force and stress on both paths. They do not measure short-range physical accuracy.

The cutoff probe uses the production sparse model with a controlled radial readout. Two opposite hidden weights use SiLU(x) − SiLU(−x) = x to select the second scalar Gaussian channel. At r꜀ = 4 Å the two directed edges give pair energy A(r)c(r), where A(r) = 2 exp(−(r − 2r꜀/3)² / (2(r꜀/3)²)) eV and c is the production cosine envelope. Isolated-atom energy is zero for this readout. Both edges stay in the supplied graph on both sides. A general trained readout can have a nonzero isolated-atom energy.

The analytic curvature just inside is +π²A(r꜀)/(2r꜀²). Outside it is zero, giving a right-minus-left jump of **−0.3741386043 eV/Å²**. The test prints both one-sided estimates and their difference at each step. This example exhibits the cosine cutoff's C1-but-generally-not-C2 limitation. Phonon accuracy, force/stress finite-difference validation across structures and dataset label conventions are outside this stage.

| Quantity | Acceptance tolerance | Basis |
|---|---|---|
| Directed edge identities, shifts and counts | Exact | Compare with brute-force strict radii and known membership at r꜀ − 10⁻⁶, r꜀ and r꜀ + 10⁻⁶ Å. The exact tie uses a dyadic origin and cell. |
| Float32 distances and inclusion | Geometry-specific B in Å | Use the production IEEE float32 bound (8u component allowance, u = 2⁻²⁴). Require every float32 pair inside r꜀ − B in the unbuffered graph and all physical float32 pairs with the precision-safe skin. CPU arithmetic only. |
| Edge-vector components | Absolute 10⁻¹² Å | Float64 evaluation of S H and a three-component strain product on cells of a few Å. |
| Orthogonal transform determinant | 12 decimal places | Float64 QR, with orientation set explicitly. |
| Energy | Absolute 10⁻¹⁰ eV and relative 10⁻¹⁰ | Existing float64 sparse/dense parity budget for different reduction orders. |
| Force and stress components | Absolute 2 × 10⁻⁹ eV/Å and 2 × 10⁻⁹ eV/Å³ respectively, relative 2 × 10⁻⁹ | Existing float64 derivative parity budgets, also used for transformed components. |
| Cutoff pair energy | 0 < E(r꜀ − δ) ≤ 2(πδ/(2r꜀))² eV, exactly zero at and outside | δ = 10⁻², 10⁻³, 10⁻⁴ Å. Each Gaussian is at most one and sin²(x) ≤ x². The final bound is 3.09 × 10⁻⁹ eV. |
| One-sided slope difference | Absolute 3 × 10⁻⁷ eV/Å | Three-point one-sided stencils at h = 10⁻³ and 5 × 10⁻⁴ Å. Substitution of the analytic pair curve gives differences of 2.81 × 10⁻⁷ and 7.01 × 10⁻⁸ eV/Å. |
| Cutoff force | Finite and outward just inside, exactly zero at and outside | Autograd samples at offsets −10⁻³, −10⁻⁶, 0 and +10⁻⁶ Å. |
| Right-minus-left curvature jump | Absolute 3 × 10⁻⁷ eV/Å² | Four-point one-sided stencils at the same two h values. The analytic curve gives truncation errors of 2.16 × 10⁻⁷ and 5.34 × 10⁻⁸ eV/Å², leaving room for float64 roundoff. |

The stencil numbers in the table come from the analytic curve. The measurement-host unittest output supplies the model measurements and runtime.
