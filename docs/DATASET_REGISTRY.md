# Dataset registry cards

Generate one card per extxyz dataset from the repository root. The tool reads the input as extxyz regardless of its filename. Only the named output files are written. Output directories must already exist.

```sh
python tools/dataset_card.py dataset.extxyz --json card.json
python tools/dataset_card.py dataset.extxyz --json card.json --md card.md \
  --meta provenance.yaml --audit label-audit.json --processed prepared.extxyz
```

## Schema version 1

An evidence-bearing value has the form `{"value": ..., "source": ...}`. Absent measurements and artifacts use `{"value": null, "source": "unavailable"}`. Absent or null human declarations use `{"value": null, "source": "missing_meta"}`. Counts and histograms have the sources given below. A coverage count of zero is a measurement.

| Field | Meaning | Source |
|---|---|---|
| `schema_version` | Integer card schema version | Generator |
| `provenance.source`, `citation`, `provenance` | Upstream source, citation, and collection or processing history | Corresponding top-level keys of `--meta` |
| `provenance.license`, `redistribution_status` | License and permission to redistribute | Meta |
| `provenance.dft_functional`, `pseudopotential`, `cutoff`, `convergence_settings` | Electronic structure method and calculation settings, including any supplied units | Meta |
| `provenance.temperature`, `pressure`, `phase` | Declared physical conditions | Meta |
| `elements`, `compositions[]` | Sorted elements and full stoichiometric counts with frame frequency | Atom rows |
| `structure_count`, `atom_count`, `atom_count_distribution` | Frames, atoms summed over frames, and frames per atom count | Frame sizes |
| `cell.frames`, `cell.determinant`, `cell.volume` | Frames supplying a lattice, signed determinant and its absolute value in cubed input length units | Raw lattice rows |
| `pbc_distribution[]` | Axis pattern such as `TFT`, frame count and fraction of **all** frames | Explicit PBC flags (a scalar applies on all axes). A missing pattern has a null value and its own count |
| `labels.<field>.frames`, `range` | Frames carrying the field and the minimum and maximum across its stored components | Frame headers or atom rows |
| `labels.forces.frame_max_norm`, `frame_max_abs_component` | Distribution of each labelled frame's largest atomic vector norm and largest absolute scalar component, respectively | Stored force vectors |
| `original_sha256`, `processed_sha256`, `audit_sha256` | SHA-256 of exact bytes, or the processed directory digest described below | Original file (`file`), optional processed file (`processed`) or directory (`processed_tree`), optional JSON report (`audit`). Every supplied audit must have a `files` array containing an entry whose `sha256` matches the original bytes |
| `cell.lattice_without_pbc_frames` | Count of frames with lattice rows and no explicit PBC flags | Raw frame headers |
| `labels.<field>.source_keys` | Number of frames using each selected key, including the per-atom property for forces | Header or Properties descriptor, using that field's alias priority |
| `duplicates.exact_hash`, `byte_identical_pairs`, `exact_hash_classes` | Hash definition, equal-geometry-byte pair count and all non-singleton classes as frame-index lists | Canonical parsed geometry |
| `duplicates.fingerprint`, `metric`, `tolerance`, `tolerance_unit` | Same-composition comparison method | Pair distances and reduced lattice |
| `duplicates.pairs_below_tolerance`, `near_only_pairs`, `near_pairs`, `near_pairs_truncated`, `pair_limit` | Total qualifying pairs, total excluding equal hashes, emitted triples, truncation flag and per-list cap | Full same-composition search |
| `duplicates.cross_size_fingerprint` | Method, bin count, bin width, cutoff, distance unit, metric and comparison tolerance | Per-atom radial coordination |
| `duplicates.cross_size_pairs_below_tolerance`, `cross_size_pairs`, `cross_size_pairs_truncated` | Total, emitted triples and truncation flag for unequal atom counts | Cross-size radial search |
| `grouping` | One integer `group_id` per frame in file order, group count, sizes, evidence, identifier coverage and fallback rule | Header identifiers or consecutive geometry records |
| `grouping.size_histogram`, `block_structure` | Base group frequencies by size. The block observation includes the candidate period in frames, support rule, eligible groups and frames, and groups and frames supporting the period | Histogram of all base groups, period evidence from untagged contiguous runs only |
| `grouping.group_id_merged`, `group_count_merged`, `merged_sizes` | Connected family ID per frame, component count and sizes indexed by merged ID | Union of the base groups using all qualifying links |
| `grouping.merge_rule`, `merge_tolerance`, `interpretation`, `split_group_field` | Merge evidence and cutoff, interpretation of IDs and recommended field for §6.2 | Registry grouping policy |

Cell and per-frame force distributions contain the minimum, median, 99th percentile and maximum. Percentiles use linear interpolation. Energy, free energy, energy per atom, stress, virial and forces have separate coverage and ranges. Within each field, aliases are selected in priority order, e.g. `energy` / `total_energy` / `REF_energy` and `forces` / `force` / `REF_forces`. Stress and virial accept six or nine stored components. Ranges use the numbers as written. Consult the digest-linked audit for units, normalization and tensor conventions. Truncated frames, malformed shapes and nonfinite measured inputs raise errors.

For a processed directory, sort regular files by relative POSIX pathname. Hash each UTF-8 pathname length (eight big-endian bytes), pathname, then the 32-byte SHA-256 of its contents, in that order. Empty directory entries have no effect. Directory inputs must contain regular files and directories only. Keep the output card outside the hashed directory.

## Provenance input

The sidecar is a mapping with the field names listed under `provenance` above. JSON supports structured values. The dependency-free YAML profile accepts indentation-based mappings, indented lists of scalars, plain and quoted single-line values, literal or folded text blocks (`|`, `|-`, `>`, `>-`), comments, and JSON-style inline collections. Use JSON for more complex YAML syntax. Omit unknown values or write `null`. Legacy top-level scalar `unknown` (case-insensitive) is normalized to the same null with `missing_meta`. Unknown top-level keys raise an error. A block list item such as `- key: value` raises an error. Quote a literal string containing a colon followed by a space. A filename or an element symbol supplies no citation, license or DFT settings.

```yaml
citation: "Example author (year), dataset DOI"
redistribution_status: null
convergence_settings:
  electronic_energy: "1e-6 eV"
```

## Counting duplicate pairs

The exact frame hash covers sorted species and matching Cartesian positions, the ordered lattice rows (or absence), and the explicit PBC pattern (or absence). Coordinate and cell values use little-endian binary64 with signed zero normalized. Sorting by species and coordinates makes the hash insensitive to atom-row permutation. Labels and trajectory identifiers are excluded. A hash seen `k` times contributes `k × (k − 1) / 2` unordered pairs.

The `byte_identical_pairs` name refers to the canonical geometry bytes. Different formatting of the same numbers can yield the same hash. Translated or rotated copies may have different hashes. `exact_hash_classes` includes every non-singleton class, without a cap. Each unlisted frame forms a singleton.

**Same-composition pairs.** Match composition, explicit PBC pattern and cell presence. Sort all interatomic distances within each unordered species pair and concatenate in species-pair order. Distances use minimum images on declared periodic axes. With unknown PBC the comparison uses the Cartesian coordinates as supplied. The separate lattice-without-PBC count flags that limitation. For a supplied cell, use its Niggli-reduced basis and append the lengths of its three vectors and three pairwise sums. Diagonal cells use the equivalent sorted lengths directly. Mixed PBC also contributes the six lengths of the reduced periodic sublattice, preserving its repeat lengths. When nonzero inactive rows make the full basis dependent, omit its unavailable features and compare frames with equal feature coverage.

A pair qualifies when the maximum absolute difference is strictly below **0.01 input length units** (0.01 Å for coordinates in Å). An empty distance list for two single atoms without a cell has distance zero. The fingerprint tolerates atom permutations, global translations and joint rotations of positions and lattice. Reflections and distinct structures with identical distance multisets can also match. `pairs_below_tolerance` includes equal hashes. Subtracting `byte_identical_pairs` gives `near_only_pairs`.

**Cross-size pairs.** Compare frames with different atom counts and the same element set, PBC pattern and cell presence. Include every directed neighbour within four input length units, including nonzero periodic images of the central atom. Bin by unordered species pair and radial distance into 16 half-open bins of width 0.25 starting at zero. Distances are rounded to 12 decimal places at bin assignment. Divide counts by the total number of atoms. Repeating a periodic cell repeats both the counts and the denominator. The strict comparison threshold is **0.05 neighbours per atom** on the largest bin difference. A lattice with unknown periodicity is excluded from this search. Similar local environments, including empty shells, can produce matches between physically distinct structures.

**Checking a split.** In both lists each triple is `[i, j, max_diff]`, where `i < j` are zero-based indices in the original file order. Compare the split memberships at both endpoints. For each exact class, check that all members are in one split. The default `--pair-limit 10000` caps each list independently. Output sorts the deterministically retained pairs by index. Both counts and all grouping links use the complete search. If a list is truncated, rerun with the cap at least as large as its reported total before using the pair list to rule out leakage.

## Assigning groups

An explicit nonempty `trajectory_id`, `traj_id`, `trajectory` or `traj` header field takes priority, in that order. Equal (field name, value) pairs share a group even when interleaved. IDs start at zero in order of first appearance. The card records the key and value as evidence for each identified group.

For untagged frames, the tool starts a new group at a change of composition, PBC or cell presence, after an identified frame, or when consecutive absolute cell volumes differ by more than 5% of the larger volume. Consecutive frames without cells use composition and PBC alone. This assigns **contiguous structural families**. Separate same-family trajectories can merge, and a discontinuity within one trajectory can split it. A bare extxyz file gives no independent evidence of trajectory identity, phase or time continuity. The card records how many frames had an identifier, including zero.

**Block structure.** For two or more untagged base groups, take the greatest common divisor of their sizes if it exceeds one. Otherwise, among repeatedly observed sizes greater than one, select the size accounting for the most frames at exactly that size (smaller wins ties). Count all eligible groups whose lengths are multiples and the frames they cover. A null period denotes insufficient evidence. Partial support identifies a periodic subset. Even unanimous divisibility cannot establish where independent trajectories began.

**Grouped holdout.** Use `group_id_merged` for the §6.2 grouped structure holdout. Two base groups link if any members have same-composition fingerprint distance strictly below 0.1 input length units or match the cross-size criterion. Take transitive closure, even across identifier values or distant file positions. Merged IDs start at zero in first-appearance order. The IDs give a heuristic lower bound on correlation. Over-merging is the safer error for split hygiene because over-splitting can conceal leakage. Both group counts describe the chosen rules. Counting base groups that straddle a contiguous split mostly reflects the placement of split boundaries.
