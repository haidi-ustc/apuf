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
