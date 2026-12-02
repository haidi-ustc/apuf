# Held-out evaluation protocol

Run `tools/evaluate.py` on an explicit directory containing `train.extxyz`, `valid.extxyz` and `test.extxyz`. It fits the baselines once and reports validation and test separately. Use validation for model selection and reserve test for the frozen comparison. The JSON identifies each split file and any supplied checkpoint by SHA-256. With no model selection the tool reports all three baselines. Repeat `--baseline` to select several, including alongside a checkpoint. Only checkpoint inference requires PyTorch.

## Observations and reductions

Let Δ denote prediction minus reference, and let Nᵢ be the number of atoms in frame i. For a list of m scalar errors x, MAE = Σ|x|/m and RMSE = √(Σx²/m). Every metric carries its unit, denominator type and actual observation count. Only paired labels and predictions contribute. A metric without observations has value `null` and a reason. The evaluator computes errors and reductions in binary64, including for predictions produced by the float32 checkpoint. Rounding can differ from historical float32 trainer logs. The stress convention and conversion follow the [physics contract](PHYSICS_CONTRACT.md).

| Metric | List of observations | Reduction | Unit and denominator |
|---|---|---|---|
| Total energy | ΔEᵢ | MAE, RMSE | eV, one vote per labelled frame |
| Per-atom energy | ΔEᵢ/Nᵢ | MAE, RMSE | eV/atom, one vote per labelled frame |
| Force component | Each Cartesian entry of ΔFᵢₐ for atom a | MAE, RMSE | eV/Å, three components per labelled atom |
| Force vector norm | √(ΔFₓ² + ΔFᵧ² + ΔF𝓏²) per atom | Arithmetic mean, median, 90th percentile | eV/Å, one vote per labelled atom |
| Full stress | Entries of the symmetric tensor error T = Δσ | MAE, RMSE for six and nine entries | eV/Å³ and GPa, six or nine components per labelled frame |
| Hydrostatic stress | h = tr(T)/3, tensile-positive | MAE, RMSE | eV/Å³ and GPa, one scalar per labelled frame |
| Deviatoric stress | Entries of D = T − hI | MAE, RMSE for six and nine entries | eV/Å³ and GPa, six or nine components per labelled frame |
| Baseline ratio | Model metric divided by the same baseline metric on the same samples | One quotient per metric and group | Dimensionless, inherits the metric's sample denominator |

Quantiles linearly interpolate the sorted list at zero-based index (m−1)q. Stress uses physical tensor shear. Six-value labels follow ASE order xx, yy, zz, yz, xz, xy. Nine-value labels represent a symmetric 3×3 tensor. Multiply each stress error statistic by 160.21766208 to convert eV/Å³ to GPa. The hydrostatic scalar has the opposite sign to pressure.

For M labelled frames, let A be the sum of absolute diagonal residuals and B the sum of absolute residuals on the three distinct off-diagonals. The independent-component MAE is (A+B)/(6M). The trainer and checkpoint-selection MAE is (A+2B)/(9M). Their ratio (nine over six) is 2(A+2B)/[3(A+B)] whenever A+B is positive. Pure shear gives 4/3 and diagonal-only error gives 2/3. With mixed errors the factor depends on their magnitudes. RMSE uses the same component weights on squared residuals before taking the square root.

## Fits and reference coverage

- **Constant** measures the benefit over a single training mean energy per atom. Fit c = meanᵢ(Eᵢ/Nᵢ) over energy-labelled training frames. Predict Nᵢc, zero Cartesian forces and zero stress.
- **Composition linear** measures what atom counts alone explain. For the training count matrix Cᵢₑ and total energies Eᵢ, fit elemental energies μ in eV/atom by ordinary least squares, minimizing Σᵢ(Cᵢμ−Eᵢ)². Predict Cᵢμ, zero forces and zero stress. Each training frame supplies one total-energy equation.
- **Radial** measures the additional energy information in local pair distances. For fingerprint xᵢ defined below, fit w to (Eᵢ−Cᵢμ)/Nᵢ by minimizing the sum of squared residuals over energy-labelled training frames plus 10⁻⁶‖w‖². Features and the penalty coefficient are dimensionless, w is in eV/atom, and the objective has units (eV/atom)². There is no extra intercept or feature scaling. Predict Cᵢμ + Nᵢxᵢ·w. This model predicts energy only. Force and stress metrics are null.
- **Frozen checkpoint** evaluates the saved configuration and weights, including its trained energy offset, with float32, TF32 disabled, deterministic PyTorch algorithms, the ASE sparse neighbour builder and a precision-guarded 0.5 Å requested skin. The model supplies energy and Cartesian derivatives. Stress inference requires periodicity, a usable volume and a stress label. Record the checkpoint's training split and selection history when interpreting an evaluation on a different split.

Read train-only elemental coefficients from `manifest.json` when present. The evaluator also recognizes the historical `dataset_manifest.json`. If no elemental coefficients are supplied, solve the energy-labelled train design by least squares. The tool checks split member digests when the manifest supplies them. A held-out stoichiometry must have coefficients for every element and belong to the row space of the labelled train count matrix. This admits identifiable new sizes and mixtures even when individual elemental coefficients are nonunique. An unsupported formula stops the run with its split, frame index and formula.

All fitted references and normalisers come from train. The physical-unit metrics need no force or stress normalisation. Split statistics do not replace offsets or scales stored in a frozen checkpoint. Each requested model gets constant and composition ratios, plus a radial comparison when radial is selected. Undefined ratios carry a reason, including a zero baseline error or unequal sample coverage.

## Where errors occur

- **Composition** uses the full Hill formula, retaining atom counts so that different cell sizes of the same element remain distinguishable.
- **Element** conditions total energy, per-atom energy and stress on frames containing that element. Forces include only atoms of that element. A mixed frame can occur in multiple element tables. Its total-energy and stress labels provide no atomwise attribution.
- **Fingerprint** uses the dataset card's directed neighbour counts per atom in 16 shells of width 0.25 Å, out to 4 Å exclusive. Each unordered pair of training elements has its own channel, with zero padding for absent pairs. Counts include applicable periodic images and exclude the central atom at zero shift. The distance to train is the minimum over training frames of the maximum absolute difference across all pair/shell coordinates, in neighbours per atom per shell and pair. Identical fingerprints yield zero distance, including when distinct geometries share a histogram. The reader uses extxyz PBC flags, defaulting to periodic with a lattice and nonperiodic otherwise.
- **Property tables** repeat all metrics for each distinct atom count. For volume |det H| in Å³/frame, number density N/V in atoms/Å³, mean coordination within 4 Å (sum of fingerprint entries, neighbours/atom), header temperature in K and fingerprint distance, group each evaluation split by its 25th, 50th and 75th percentiles. Values equal to a cut enter the lower bin. The report gives observed minima, maxima and frame counts of nonempty bins. These descriptive cuts use covariates only and can differ across splits. Missing properties are counted separately with a reason. Density and volume require positive cell volume. Temperature uses an explicit `temperature_K` or `temperature` header.

## Interpreting comparisons

For the same labelled samples and denominator, a smaller error means a smaller residual under that particular reduction. A ratio below one means improvement over the named baseline on those samples. Changes in split membership, composition, or component weighting can change a score without any change in model weights. A difference alone establishes neither statistical significance nor generalisation beyond the evaluated distribution. A checkpoint trained on overlapping frames cannot establish held-out performance on those frames.

Repeat `--seed N` to record requested seeds. All three baselines use deterministic fits. One frozen checkpoint represents one fitted model. The observed value is the one-run mean, and the across-fit standard deviation is null with a reason. Estimating training variability requires independently fitted models. Use the same held-out split and preserve each fit's identity when comparing them.
