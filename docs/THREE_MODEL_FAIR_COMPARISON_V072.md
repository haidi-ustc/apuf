# APUF-Lite v0.7.2 — stress-unit harmonization and three-framework comparison

## 1. Why v0.7.1 stress weighting was not comparable

The supplied Hermes source audit reports the previous APUF objective:

`L_APUF = (L_E + 10 L_F) / B + 1 * L_S(eV/A^3) / n_s`.

MatterSim M3GNet and CHGNet use:

`L = L_E(eV/atom) + 1 * L_F(eV/A) + 0.1 * L_S(GPa)`.

The source confirms:
- MatterSim `Potential.loss_calc`: energy per atom, raw force MSE, stress MSE multiplied by `stress_loss_ratio` (default 0.1); the comparison script supplies stress labels in GPa.
- CHGNet `CombinedLoss`: energy, force and stress MSE with default ratios 1, 1 and 0.1; the comparison script supplies stress labels in GPa.
- APUF `training_sample_loss`: per-atom energy MSE, force component MSE and stress component MSE in the model's eV/A^3 convention.

Conversion:

`1 eV/A^3 = 160.21766208 GPa`.

Therefore:

`MSE(stress_GPa) = 160.21766208^2 * MSE(stress_eV_A3)`,

and the common stress objective corresponds to an eV/A^3-space coefficient:

`0.1 * 160.21766208^2 = 2566.97`.

This is the exact unit conversion for the squared residual. It does not by itself guarantee identical parameter-gradient magnitudes, because the models, internal normalizers and Jacobians differ.

The previous APUF default (`lambda_stress=1` in eV/A^3) was therefore not comparable to the 0.1 GPa^2 coefficient used by MatterSim/CHGNet. The old APUF `lambda_force=10` also differed from their force coefficient 1. v0.7.2 changes the default force coefficient to 1 and the default stress objective to 0.1 in GPa units. To reproduce the old APUF objective explicitly, use `--lambda-force 10 --lambda-stress 1 --stress-loss-unit eV_A3 --stress-per-batch 1`.

## 2. v0.7.2 common loss profile

The v0.7.2 APUF training defaults and three-model comparison use:

- Energy coefficient: 1.0, MSE, eV/atom.
- Force coefficient: 1.0, MSE, eV/A.
- Stress coefficient: 0.1, MSE, GPa.
- Every labelled structure in each batch contributes stress loss by default (`stress_per_batch` resolves to `batch_size`).
- Test metrics are always reported as energy eV/atom, force eV/A, stress eV/A^3 and GPa.

APUF implements the same stress objective by converting only the stress residual used for optimization:

`residual_GPa = (stress_pred_eV_A3 - stress_label_eV_A3) * 160.21766208`.

`lambda_stress=0.1` is applied after that conversion. Stress MAE reporting remains in the original physical units; no labels or predictions are rewritten on disk.

For batch size 8, `--stress-per-batch 8` ensures all 8 structures contribute stress loss. If some frames lack stress labels, all available labelled frames are used.

## 3. Energy references and force normalizers

All composition references are fitted on the training split only:

- APUF: least-squares elemental reference in `atomic_energy`.
- MatterSim: train-only per-species linear-regression energy shift. The common comparison disables its optional per-species force-RMS scaling so force loss remains in physical eV/A.
- CHGNet: `AtomRef.fit(train_structures, energy_per_atom)` using CHGNet's own composition linear regression. No pretrained AtomRef is loaded.

The old CHGNet comparison script manually initialized a single-element reference and sampled with replacement. v0.7.2 now fits AtomRef from the train split and uses the same deterministic `CoverageShuffle` cycle as APUF/MatterSim.

## 4. Same data and structure budget

`benchmarks/compare_three_models.py` runs all three models sequentially, on the same fixed train/valid/test extxyz files, seed, epochs, structures-per-epoch and batch size.

Default common run:
- 10 epochs
- 1000 structures per epoch
- batch size 8
- seed 42
- same precomputed split files
- shared initial learning rate (default 5e-4)
- from-scratch model initialization (no pretrained weights)

Each framework gets the same per-epoch index sequence:
- If sampling the full train split, deterministic `Random(seed + epoch)` permutation.
- If sampling a subset, `CoverageShuffle` without replacement across cycle boundaries.

The test split is evaluated once after validation-based model selection. The master report records each framework's config and wall time.

## 5. What is and is not fully controlled

Controlled:
- train/valid/test files;
- seed and sampled structure sequence;
- number of epochs and structures visited;
- effective optimizer batch size;
- MSE task coefficients and physical units;
- stress supervision density;
- test metric definitions and units;
- train-only elemental reference fitting.

Not identical:
- checkpoint selection: APUF uses its normalized E/F/S validation score, MatterSim uses its combined validation loss with EMA weights, and CHGNet's native Trainer selects `bestE` by validation energy MAE;
- architecture and effective capacity;
- optimizer implementation and epsilon (the initial learning rate is shared);
- scheduler;
- EMA/weight averaging;
- gradient clipping;
- internal framework graph construction and kernels.

Consequently, this is a controlled common-objective framework comparison, not an assertion that every optimizer detail is identical. The JSON report explicitly records this limitation.

## 6. Separate environments

The three frameworks may require incompatible PyTorch/CUDA versions. The master script supports a different interpreter for each framework:

`--python-apuf /path/to/pes/.venv/bin/python`
`--python-mattersim /path/to/pes/.venv-apuf-bench/bin/python`
`--python-chgnet /path/to/pes/.venv-apuf-bench/bin/python`

Runs are sequential so they do not compete for the same GPU.

## 7. Commands

```bash
python benchmarks/compare_three_models.py \
  --train results/split/train.extxyz \
  --valid results/split/valid.extxyz \
  --test results/split/test.extxyz \
  --epochs 10 \
  --max-steps-per-epoch 1000 \
  --batch-size 8 \
  --seed 42 \
  --device cuda \
  --python-apuf ../.venv/bin/python \
  --python-mattersim ../.venv-apuf-bench/bin/python \
  --python-chgnet ../.venv-apuf-bench/bin/python \
  --out-dir results/three_model_common_v072
```

Outputs:
- `three_model_comparison.json`
- `apuf/train.log`, `apuf/training_timing.json`, `apuf/apuf.pt`
- `mattersim.log`, `mattersim.json`
- `chgnet.log`, `chgnet.json`

## 8. Interpretation of the supplied ablation

The Hermes-provided 10k / 10-epoch stress-weight ablation reports:
- lambda_S=1, one stress sample/batch: S=0.00305 eV/A^3
- lambda_S=1, eight samples/batch: S=0.00304
- lambda_S=1000, one sample/batch: S=0.00201
- lambda_S=1000, eight samples/batch: S=0.00147

Those values are supplied in the user message; the corresponding `driver/results/s11_v071/ablation_table.json` was not present in the uploaded source archive, so this package does not claim to have independently re-read that JSON.

The results support the hypothesis that the previous stress objective was underweighted and sparsely supervised. v0.7.2 tests the unit-consistent coefficient 0.1 in GPa^2 directly. It is a new experiment, not a claim that the stress gap is already solved.

## 9. Required acceptance checks

- stress-unit conversion test: GPa MSE equals `GPA^2` times eV/A^3 MSE;
- APUF training sample loss uses converted stress residual only for optimization;
- APUF evaluation metrics remain in eV/A^3 and GPa;
- MatterSim comparator uses raw physical force units by default;
- CHGNet AtomRef is fitted only from training structures;
- CHGNet sampler uses the same coverage sequence;
- three-model comparison CLI works without importing framework packages in the master process;
- Python unit tests and OneKey acceptance pass.
