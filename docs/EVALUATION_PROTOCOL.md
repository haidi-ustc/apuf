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

## Stage v0.7.3 sealed-screening helpers (plan v2 §3–§5)

Screening and confirmation score only train and valid. The test split is opened once, in the terminal evaluation, and only by naming it. `tools/evaluate.py` and the harness's default mode read test, so plan v2 does not use them before step 5.

**Denominators** (`tools/constant_baseline.py`). The constant c is the mean E/N over energy-labelled train frames. The baseline predicts N·c, zero force and zero stress. On each named split the tool reports the per-atom energy MAE (frame votes), the mean |force component| (pooled Cartesian components) and the mean |stress entry| over nine entries, in eV/Å³ and GPa. It reuses `fit_baselines`, `errors` and `metrics` above. Train is always read, because it is the fit source. Any other split is opened only when named. Files are checked against `manifest.json` digests when the manifest lists them.

```
python tools/constant_baseline.py --split-dir "$S" --split train --split valid --json "$O/step0/denom.json"
```

**Per-frame residuals** (`eval-ckpt --per-frame-out`). The CSV has one row per (split, frame, graph config): `label_energy_per_atom_eV`, `energy_residual_eV_atom` (prediction − label), `force_mae_eV_A` with `force_components`, nine-entry `stress_mae_eV_A3` with `stress_components`, and label magnitudes. Σ(mae·components)/Σ components reproduces the pooled metric exactly. The report records the checkpoint's SHA-256.

```
python tools/diagnose_v071.py eval-ckpt --ckpt "$CKPT" --split-dir "$S" --split train --split valid \
  --skins 0.5 --builders ase --device cuda --per-frame-out "$O/step0/s42.csv" --json-out "$O/step0/s42.json"
```

**Group bootstrap** (`tools/group_bootstrap.py`). Resampling draws the split builder's own units, never single frames. The manifest's `split_field` grouping in the dataset card (checked against `card_sha256`) is merged through the card's exact, near and cross-size duplicate links by `build_splits.whole_units`. Every resample draws U units with replacement, and each MAE is a ratio of sums over the drawn frames. All labels share the draws, so differences against `--reference` are paired. `--mean NAME=A,B,C` averages labels (for example seeds) per resample. `--constant-json` adds model/constant ratios. The CSV must cover every frame of the split exactly once.

```
python tools/group_bootstrap.py --split-dir "$S" --card "$CARD" --split test \
  --per-frame R0_42=… --per-frame R0_43=… --per-frame R0_44=… \
  --per-frame F_42=… --per-frame F_43=… --per-frame F_44=… \
  --mean R0=R0_42,R0_43,R0_44 --mean F=F_42,F_43,F_44 --reference R0 \
  --constant-json "$O/final/denom_test.json" --resamples 10000 --seed 0 --json-out "$O/final/ci.json"
```

**Checkpoint-configured contract tests.** Set `APUF_CONTRACT_CKPT=<checkpoint>` and the invariance, dense/sparse parity and finite-difference force/strain contracts build their model from that checkpoint's stored architecture: width, rank, radial channels, angular flags and species rank. The weights are seeded random and the cutoff stays the fixture's 3 Å. Without the variable they use the historical small model. Each run prints `[CONTRACT] architecture source=…`.

```
APUF_CONTRACT_CKPT="$O/C2_s42/apuf.pt" python -m unittest -v \
  tests/test_invariance_contract.py tests/test_geometry_contract.py tests/test_derivative_contract.py
```

**Efficiency benchmark of the real configuration.** `--config-from-ckpt` (or `--hidden/--rank/--radial-channels/--cutoff/--max-z`) times the actual model. The defaults remain 32/4/3/4.5/118. `--json-out` records parameters, per-phase latency, peak memory and cost-model structures/s.

```
python benchmarks/benchmark_apuf_invariant.py --device cuda --config-from-ckpt "$CKPT" --element 3 \
  --atoms 32 --steps 50 --warmup 5 --backend sparse --batch-size 8 --stress-per-batch 8 --json-out "$O/bench.json"
```

**Harness as the single entry point.** `benchmarks/compare_three_models.py` forwards `--common-stress-weight` and `--common-force-weight` to all three models, and `--apuf-hidden/-rank/-radial-channels/-angular-species-rank/-cutoff/-grad-clip` to APUF. The run JSON stores every subprocess argv (`commands`), the harness arguments (`harness_args`), and the APUF checkpoint path and SHA-256. Without `--test` the run is a sealed APUF-only screen: `--skip-mattersim --skip-chgnet` are required, and no test file reaches the trainer.

```
python benchmarks/compare_three_models.py --train "$S/train.extxyz" --valid "$S/valid.extxyz" \
  --epochs 40 --max-steps-per-epoch 1500 --batch-size 8 --seed 42 --device cuda \
  --apuf-radial-channels 8 --skip-mattersim --skip-chgnet --out-dir "$O/C2_s42"
```
