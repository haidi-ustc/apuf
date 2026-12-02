# Evaluation split policies

Use **grouped** for headline accuracy on unseen structural families. For generalisation claims, use **chronological** for later snapshots of known families, **composition_holdout** for unseen formulas, and **environment_ood** for pressure or density extremes. In each regime, select hyperparameters and checkpoints on **valid**, freeze the model and preprocessing, and report **test** once. The historical 6,007/751/751 sequential split remains the control for reproducing the v0.7.2 comparison.

## Build and audit a split

Run from the repository root with the original extxyz and its schema-v1 registry card. These commands use the source path recorded in the Li label audit.

```sh
LI=/home/mvd/dev/pes/data/Li.xyz
CARD=reports/s17_li_card.json
for regime in chronological grouped composition_holdout environment_ood
do
  python tools/build_splits.py "$LI" --card "$CARD" --regime "$regime" --out "results/s18/$regime"
done
```

Defaults are `--ratios .8/.1/.1`, `--seed 0` and `--split-field group_id_merged`. Ratios are positive train/valid/test fractions summing to one. Group integrity and holdout criteria determine achievable sizes. The three whole-group policies also accept `--split-field group_id` for studies of the card's base families. The merged field incorporates transitive same- and cross-size structural links and is the headline setting. See [Dataset registry cards](DATASET_REGISTRY.md).

All four policies verify the source digest, frame count, complete index partition, nonempty splits, every exact geometry class and every triple in `duplicates.near_pairs`. Incomplete or truncated near-pair evidence requires a new card with a sufficient pair limit. Whole-group policies join selected groups connected by an exact class or near pair before allocation, then independently check the final ownership of each group, class and pair. Cross-size radial similarity is part of the card's merged-group rule. The near-pair counter refers specifically to the same-composition list.

The CLI exits nonzero on failure. Leakage diagnostics on stderr include crossing counts and the offending groups, exact classes or near-pair triples. A successful build publishes five files together. Repeating an identical build in the same directory succeeds. A directory containing different artifacts requires a separate destination.

## Regimes

**Chronological.** Sort each merged group's frames by original file index and round the two cumulative ratio targets to the nearest integer, with ties rounded up. Reserve at least one frame per split in groups of three or more. A two-frame group contributes its first frame to train and its second to test. A singleton contributes to train. Count group overlap deliberately. Within each family, a test frame must follow its training frames, and validation must precede test wherever present. A cut through an exact class or near pair fails with evidence. File order is a proxy for time. The Li card has no trajectory identifiers, and its inferred 20-snapshot period has partial support.

**Grouped.** Stratify whole units by their set of full formulas and by frame count in bins 1, 2–3, 4–7, 8–15, and so on. Shuffle with the seed, then visit largest first, preserving the shuffle for equal sizes. For each placement, compute the target frame count through the current unit minus the frames already assigned, both globally and within its stratum. Choose the split with the largest sum of these deficits. Ties use train, valid, test order. Reserve sufficient units to populate empty splits. The Li card contains a 3,560-frame merged family, so exact proportions within every stratum are infeasible.

**Composition holdout.** Identify a composition by its full Hill formula, retaining atom counts. Evaluate Li8 and Li12 jointly and each other observed formula separately. Send every unit containing a matching frame to test, including all its other compositions. Allocate the remaining units in the requested train-to-valid ratio. A candidate is usable if validation has at least one group and training retains at least `ceil(structure_count × requested_valid_fraction)` frames (751 for Li at the default ratios). This explicit minimum keeps very small training remnants from winning. Select the usable candidate with the most matching frames. Incidental frames added by group closure do not increase its rank. Ties follow candidate order, with the joint Li candidate first and remaining formulas sorted lexically. Check held-out formula membership again against the final assignment.

| Li candidate, default seed | Matching frames | Train | Valid | Test after keeping groups whole |
|---|---:|---:|---:|---:|
| Li8 + Li12 | 83 | 6,601 | 825 | 83 |
| Li32 | 2,652 | 1,934 | 241 | 5,334 |
| Li16 (selected) | 4,774 | 844 | 105 | 6,560 |

**Environment OOD.** Before consulting pressure or density for allocation, partition whole units into training-eligible and reserved validation pools with the grouped algorithm and the renormalised train-to-valid ratio. Fit linear percentiles using the recorded training-eligible indices only. The upper tail is strictly above the 90th percentile of `abs((σxx + σyy + σzz) / 3)`. For six stored components the first three are the diagonal. For nine use entries 0, 4 and 8. The Li audit resolves stress units as eV/Å³. When eligible stress coverage is incomplete, use the upper tail of atom number density, `N / abs(det(cell))`, in atoms/Å³ for Li. When all eligible densities are available, also select frames strictly below the 10th density percentile. Strict inequalities keep ties at the cutoff in distribution and a constant observable yields no tail. Applying a cutoff requires that observable on every frame.

Freeze the thresholds, evaluate the predicates on both pools and move each entire unit with any tail frame to test. Recheck both predicates against final ownership. The calibration pool can contain frames subsequently moved to test. The cutoffs describe the training-eligible distribution **before** removal. Refitting on the remaining central distribution would change the experiment. Keep surviving train and validation assignments when possible. If either empties, repartition the surviving units for train and validation without refitting thresholds. An empty required split fails. For Li at seed 0, 6,675 frames calibrate the thresholds, 834 are reserved, and whole-group exclusion sends 4,955 frames to test, including 3,552 outside both tails.

## Train-only statistics

After all leakage checks pass, read training energy labels by index. For each full formula, take the arithmetic mean of the per-frame energy divided by atom count. Multiplying that reference by the formula's atom count gives its total-energy reference. Total-energy aliases follow registry priority (`energy`, `total_energy`, `REF_energy`). An explicit `energy_per_atom` label is already divided. A missing or nonfinite training energy fails. Report the frame-weighted mean and population standard deviation of per-atom training energies as the available normalization. Both manifest fields use `{"basis": "train_only", "values": ...}`. A composition absent from training has no fitted reference. For Li the energy statistics are in eV/atom.

## Manifest schema v1

`assignment.json` maps `train`, `valid` and `test` to sorted zero-based original file indices. Each corresponding `.extxyz` contains those source frame records in index order, preserving headers, atom rows and labels. The following fields are in `manifest.json`.

| Fields | Meaning |
|---|---|
| `schema_version`, `regime`, `seed`, `ratios`, `split_field` | Schema version, selected algorithm and effective CLI settings. Ratio keys are split names. |
| `builder_sha256`, `dataset_sha256`, `card_sha256`, `label_audit_sha256` | Digests of the builder, original extxyz, card and card-linked label audit. The last can be null. |
| `structure_count`, `merge_rule`, `block_structure` | Frame total and the card's grouping evidence. |
| `splits.<name>` | Achieved frame count and fraction, distinct group count, histogram of group sizes **within this split**, and counts by full formula. |
| `policy` | Chronological order and overlap intent, or grouped strata. Composition records each candidate's matching count, three split sizes and usability, the training minimum, selected formulas, all test groups, mixed groups moved and collateral frame count. |
| `policy` for environment OOD | Threshold basis, interpolation, training-eligible indices and count, calibration-excluded count, pressure p90 and density p90/p10 (null if unused). High- and low-tail counts and fractions refer to all frames. Eligible-tail fractions use the calibration pool. Excluded count and fraction cover the final whole-group test set. Collateral count covers frames satisfying neither predicate. `reallocated_survivors` records whether train and valid required repartitioning. |
| `leakage` | Group count, overlap permission, count and IDs, temporal violations, near pairs and exact classes checked, crossing counts and lists, and held-out frames outside test. Only deliberate chronological group overlap can be nonzero among the boundary violations. |
| `reference_energy_per_atom`, `energy_per_atom_normalization` | Train-only fitted values by formula, and overall training mean and standard deviation. |
| `checkpoint_selection`, `frozen_report_once` | Validation and test roles. |
| `artifact_sha256` | SHA-256 by filename for the index assignment and all three extxyz files. |
