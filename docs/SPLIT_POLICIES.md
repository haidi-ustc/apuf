# Evaluation split policies

Use **grouped** for headline accuracy on unseen structural families. Use **chronological** for later snapshots of known runs, **composition_holdout** for unseen formulas, and **environment_ood** for extremes on the recorded axes. A refused split supports no accuracy claim. Select checkpoints and hyperparameters on validation, freeze the model and preprocessing, and score test once. Quarantine frames are excluded from training, selection, scoring and fitted statistics.

## Contamination of the published v0.7.2 benchmark

The historical sequential 6,007/751/751 benchmark contains **378 cross-boundary supercell duplicates**. The Li card lists 3,270 cross-size pairs, all at maximum difference 0.0. They are treated as duplicate structures in different cells. There are 193 train–valid and 185 train–test crossings, involving 186 distinct frames (102 train, 41 valid, 43 test). **43 of the 751 published test frames (5.7%) have a duplicate in training.** This compromises the independence of the published accuracy measurement. The counts alone cannot determine a corrected accuracy. The historical control remains available for reproduction.

The first s18 chronological split also leaked. Reconstructing its merged-group cuts gives 315 train–test, 22 train–valid and 4 valid–test cross-size crossings. The schema-v1 manifests under `reports/s18_*` describe that first implementation. Regenerate schema-v2 manifests for new evaluations.

## Driver commands

Use the original extxyz whose SHA-256 matches the card. From the repository root, the following commands reproduce the seed-0 proposals. The environment command on Li intentionally exits nonzero. The last command diagnoses the historical benchmark and also exits nonzero.

```sh
LI=/home/mvd/dev/pes/data/Li.xyz
CARD=reports/s17_li_card.json
python tools/build_splits.py "$LI" --card "$CARD" --regime grouped --out results/s18_v2/grouped
python tools/build_splits.py "$LI" --card "$CARD" --regime chronological --out results/s18_v2/chronological
python tools/build_splits.py "$LI" --card "$CARD" --regime composition_holdout --out results/s18_v2/composition_holdout
python tools/build_splits.py "$LI" --card "$CARD" --regime environment_ood --out results/s18_v2/environment_ood
python tools/build_splits.py "$LI" --card "$CARD" --regime grouped --audit-assignment results/three_model_common_v072/split/dataset_manifest.json
```

Defaults are `--ratios .8/.1/.1` and `--seed 0`. Chronological requires `group_id`. The other policies default to `group_id_merged` and also accept `--split-field group_id`. All require disjoint, exhaustive indices, nonempty train/valid/test, and at least `ceil(0.5 × requested_train_fraction × N)` training frames (3,004 for Li). For an existing index assignment, v2 manifest or historical indexed split manifest, `--audit-assignment` checks boundaries and guards without publishing files. Supply the original regime settings when auditing holdouts.

| Li regime at seed 0 | Train | Valid | Test | Quarantine | Outcome |
|---|---:|---:|---:|---:|---|
| Chronological | 7,129 | 133 | 247 | — | Accepted. Every test frame has an earlier training frame in its base run. |
| Grouped | 6,008 | 750 | 751 | — | Accepted. All four assignment and extxyz digests match the first grouped split. |
| Composition | 6,601 | 825 | 83 | — | Accepted. Li8 and Li12 are absent from train and valid. |
| Environment | 1,812 | 745 | 1,403 | 3,549 | Refused. The training floor, test group share and cross-size boundary checks all fail. |

## Leakage checks and allocation

**All regimes** verify source digest and frame count, the complete exact-hash classes, and both complete card pair lists. A truncated pair list requires regenerating the card with a sufficient `--pair-limit`. The audit checks endpoints independently of allocation. It records exact and near crossings separately from cross-size crossings, including nonzero-distance cross-size pairs. Zero-difference counts derive directly from each triple's third value. In a whole-group allocation, a connected unit contains all frames joined by the selected group IDs, exact classes, near pairs or cross-size pairs. Every pair must stay together, including at the test–quarantine boundary. Leakage errors on stderr include the offending indices and counts by split pair. Guard failures report proposed sizes and reasons. A refusal publishes no split. See [Dataset registry cards](DATASET_REGISTRY.md).

**Chronological.** Within each base group, order frames by source index. Start with the requested cumulative ratios rounded to nearest, ties up, reserving one frame per split in groups of three or more. A two-frame group contributes its first frame to train and its second to test. A singleton starts in train. Keep a merged family spanning multiple base groups together. The card supplies the family membership but omits some individual merge endpoints, so all such frames stay in train along with each base run's first snapshot. Propagate earlier memberships across duplicate links and backwards through each run until boundaries satisfy every constraint. The final audit checks temporal order, earlier training support, merged links and all duplicate lists. Base groups may overlap deliberately. File order is a **time proxy**. The test horizon is the difference in original indices from the nearest earlier training frame in the same base group. On Li its quartiles are 1, 2 and 2 file-index steps, with range 1–8.

**Grouped.** Stratify units by their full formula set and frame count in bins 1, 2–3, 4–7, 8–15, and so on. Shuffle with the seed and visit largest first, preserving the shuffle for ties. For each placement, select the largest sum of global and within-stratum frame deficits relative to the ratios through the current unit. Break ties in train, valid, test order and reserve enough units to populate empty splits. Independently check all group boundaries.

**Composition holdout.** By default, pool observed formulas rarer than the requested test frame count into one candidate and evaluate each remaining formula separately. If all formulas are rare, evaluate single formulas. The card supplies full stoichiometries and frequencies. To specify candidates explicitly, repeat `--candidate`, for example `--candidate Li8+Li12 --candidate Li32 --candidate Li16`. Move every unit containing a matching frame to test. Split remaining units in the requested train-to-valid ratio. Reject candidates with insufficient training frames, empty validation, more collateral than matching frames, or scored formulas unsupported by the training elemental reference. Select the viable candidate with the most matching frames, breaking ties in candidate order. Verify the final test set against the complete group closure of the held-out formulas.

| Li candidate | Matching | Collateral | Train / valid / test | Selection |
|---|---:|---:|---|---|
| Li8 + Li12 | 83 | 0 | 6,601 / 825 / 83 | Passes all guards |
| Li32 | 2,652 | 2,682 | 1,934 / 241 / 5,334 | Below the training floor and above the collateral limit |
| Li16 | 4,774 | 1,786 | 844 / 105 / 6,560 | Below the training floor |

**Environment OOD.** Before using environment values, allocate training-eligible and reserved validation units by the renormalised train-to-valid ratio. Compute linear percentiles on the recorded eligible indices only. The default upper and lower axes both use input number density, `N / abs(det(cell))` in atoms/Å³. Select strictly above p90 and strictly below p10. Use `--upper-axis pressure` to select the upper tail on the stress label `abs(tr(σ) / 3)` in eV/Å³, or `--no-low-density` to request only the upper tail. The manifest declares both axes and whether selection uses labels. A missing measurement or an empty requested tail fails the build.

Freeze the cutoffs, classify both pools, send tail frames to test and send every other member of each touched unit to quarantine. Only test and quarantine may share a group. Verify test purity, the exact quarantine membership, and absence of duplicate crossings. Keep surviving train/valid assignments, reallocating surviving units if either split empties. Calibration describes the eligible population before removal. A final test group may own at most 25% of scored tail frames. On Li, group 571 supplies 502 of 1,403 test frames (35.78%), training falls below 3,004, and 443 zero-difference pairs would cross test–quarantine. All 443 stay outside training and validation. The proposed split is refused.

## Fitted statistics and units

All fitted fields carry `basis: train_only`. Fit total energy in eV by least squares to the per-frame element counts, `E = Σ n_el μ_el`. Record the ordered elements, coefficients in eV/atom, energy keys with training-frame counts, design rank, frame count and RMS total-energy residual in eV/frame. Check that the input stoichiometry of every validation and test formula lies in the training design's row space. This catches missing elements and unidentified combinations in rank-deficient fits. A held-out formula in that span can be scored directly with the fitted coefficients.

Energy aliases in priority order are `energy`, `total_energy`, `REF_energy`, then `energy_per_atom` multiplied by atom count for the fit. Missing training energy fails. Also record descriptive per-formula mean energy per atom and the overall frame-weighted mean and population standard deviation in eV/atom. Force RMS is per Cartesian component over all labelled training atoms (eV/Å). Stress mean and population standard deviation are per labelled training frame in ASE Voigt order xx, yy, zz, yz, xz, xy (eV/Å³). Each field records label coverage. A wholly absent force or stress channel has zero coverage and null values. Units assume the Li audit's extxyz conventions.

## Manifest schema v2

| Fields | Contents |
|---|---|
| `schema_version`, `regime`, `seed`, `ratios`, `split_field`, `structure_count` | Effective configuration and source frame count. |
| `assignment`, `splits`, `artifact_sha256` | Complete sorted zero-based indices for each role, frame counts and fractions, group and formula histograms, and SHA-256 of `assignment.json` and every extxyz. Source frame bytes are preserved. Environment outputs include `quarantine.extxyz` even if it is empty. |
| `builder_sha256`, `tool_sha256`, `dataset_sha256`, `card_sha256`, `label_audit_sha256`, `versions` | Digests of the builder, card and label-audit tool sources, original extxyz, card and linked label report (if supplied), and Python, NumPy and ASE versions. |
| `merge_rule`, `block_structure`, `policy` | Card grouping evidence and regime-specific evidence. Chronological includes the time proxy and horizon histogram, range and quartiles. Composition includes each candidate's sizes and rejection reasons. Environment includes eligible indices, explicit axes, thresholds with units, counts, fractions, and exclusions. |
| `leakage`, `selection_guards` | Checked classes and pairs, illegal boundaries, intentional chronological overlap, holdout and quarantine checks. Cross-size fields include `crossing_cross_size_pairs` with indices and differences, counts by split pair, distinct affected frames by role, and zero-difference counts. Guards record the training floor and achieved sizes, and the maximum test group share for environment splits. |
| `elemental_reference`, `reference_energy_per_atom`, `energy_per_atom_normalization`, `force_rms`, `stress_statistics` | Train-only fits and descriptive statistics, with units. |
| `selected_on_label_values`, `checkpoint_selection`, `frozen_report_once`, `quarantine_role` | Label-selection disclosure and permitted uses of validation, test and quarantine. |
