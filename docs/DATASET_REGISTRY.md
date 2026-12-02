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
| `original_sha256`, `processed_sha256`, `audit_sha256` | SHA-256 of exact bytes, or the processed directory digest described below | Original file (`file`), optional processed file (`processed`) or directory (`processed_tree`), optional JSON report (`audit`). A stage-16 report must include the original digest among its files |
| `duplicates` | Canonical geometry hash, exact pair count, fingerprint, distance metric, strict tolerance and pair counts | Frame geometry and PBC |
| `grouping` | One integer `group_id` per frame in file order, group count, sizes, evidence, identifier coverage and fallback rule | Header identifiers or consecutive geometry records |

Cell and per-frame force distributions contain the minimum, median, 99th percentile and maximum. Percentiles use linear interpolation. Energy, free energy, energy per atom, stress, virial and forces have separate coverage and ranges. Within each field, aliases are selected in priority order, e.g. `energy` / `total_energy` / `REF_energy` and `forces` / `force` / `REF_forces`. Stress and virial accept six or nine stored components. Ranges use the numbers as written. Consult the digest-linked audit for units, normalization and tensor conventions. Truncated frames, malformed shapes and nonfinite measured inputs raise errors.

For a processed directory, sort regular files by relative POSIX pathname. Hash each UTF-8 pathname length (eight big-endian bytes), pathname, then the 32-byte SHA-256 of its contents, in that order. Empty directory entries have no effect. Directory inputs must contain regular files and directories only. Keep the output card outside the hashed directory.

## Provenance input

The sidecar is a mapping with the field names listed under `provenance` above. JSON supports structured values. The dependency-free YAML profile accepts indentation-based mappings, indented lists of scalars, plain and quoted single-line values, literal or folded text blocks (`|`, `|-`, `>`, `>-`), comments, and JSON-style inline collections. Use JSON for more complex YAML syntax. Missing provenance is reported as missing. A filename or an element symbol supplies no citation, license or DFT settings.

```yaml
citation: "Example author (year), dataset DOI"
redistribution_status: unknown
convergence_settings:
  electronic_energy: "1e-6 eV"
```

## Counting duplicate pairs

The exact frame hash covers sorted species and matching Cartesian positions, the ordered lattice rows (or absence), and the explicit PBC pattern (or absence). Coordinate and cell values use little-endian binary64 with signed zero normalized. Sorting by species and coordinates makes the hash insensitive to atom-row permutation. Labels and trajectory identifiers are excluded. A hash seen `k` times contributes `k × (k − 1) / 2` unordered pairs.

Near comparisons require matching composition, PBC pattern and cell presence. For each unordered species pair, sort **all interatomic distances** and concatenate the blocks in species-pair order. Distances use minimum images on explicitly periodic axes and ordinary Cartesian distances when flags are absent. For a supplied cell, append the lengths of its three vectors and their three pairwise sums. These six lengths encode lattice shape in the supplied basis and use the same length scale as interatomic distances.

A pair qualifies when the largest absolute difference across fingerprint components is strictly below **0.01 input length units** (0.01 Å for coordinates in Å). This supplies a small, interpretable geometric tolerance that applies to every distance and cell feature. A single atom without a cell has an empty distance list and zero fingerprint distance to another such atom of the same species and PBC. The sorted-distance fingerprint tolerates atom permutations, global translations and joint rotations of positions and lattice. Reflections and distinct structures with identical distance multisets can also match. A change of lattice basis can change the cell features.

`exact_pairs` counts equal frame hashes. `pairs_below_tolerance` includes exact pairs and `near_only_pairs` subtracts them. The generator counts multiplicities and uses a sorted fingerprint coordinate to bound the candidate search before comparing full vectors. Counts represent unordered pairs, so a cluster of three matching frames contributes three pairs.

## Assigning groups

An explicit nonempty `trajectory_id`, `traj_id`, `trajectory` or `traj` header field takes priority, in that order. Equal (field name, value) pairs share a group even when interleaved. IDs start at zero in order of first appearance. The card records the key and value as evidence for each identified group.

For untagged frames, the tool starts a new group at a change of composition, PBC or cell presence, after an identified frame, or when consecutive absolute cell volumes differ by more than 5% of the larger volume. Consecutive frames without cells use composition and PBC alone. This assigns **contiguous structural families**. Separate same-family trajectories can merge, and a discontinuity within one trajectory can split it. A bare extxyz file gives no independent evidence of trajectory identity, phase or time continuity. The card records how many frames had an identifier, including zero.
