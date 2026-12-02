"""Build and audit PLAN §6.2 extxyz splits using a digest-bound registry card."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
from itertools import islice
import json
import math
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from ase.formula import Formula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_labels import columns, first_key, header_fields, STRESS_KEYS
from tools.dataset_card import cell_and_pbc, geometry, MergedFamilies

SPLITS = ("train", "valid", "test")
REGIMES = ("chronological", "grouped", "composition_holdout", "environment_ood")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


@dataclass
class Frame:
    raw: bytes
    header: dict
    formula: str
    n: int


def read_frames(data):
    source = BytesIO(data)
    frames = []
    for line in source:
        if not line.strip():
            continue
        n = int(line)
        comment = source.readline()
        if n <= 0 or not comment:
            raise ValueError(f"invalid header at frame {len(frames)}")
        rows = list(islice(source, n))
        if len(rows) != n:
            raise ValueError(f"truncated frame {len(frames)}")
        header = header_fields(comment.decode())
        arrays = columns(header.get("Properties", "species:S:1:pos:R:3"),
                         [row.decode() for row in rows])
        species, _ = geometry(arrays, n)
        formula = Formula.from_dict(Counter(species)).format("hill")
        frames.append(Frame(b"".join([line, comment, *rows]), header, formula, n))
    return frames


def check_card(card, n, field):
    if card["schema_version"] != 1 or card["structure_count"] != n:
        raise ValueError("card schema or frame count mismatch")
    groups = card["grouping"][field]
    if len(groups) != n or any(type(g) is not int or not 0 <= g < n for g in groups):
        raise ValueError(f"invalid {field} vector")
    dup = card["duplicates"]
    near = dup["near_pairs"]
    if dup["near_pairs_truncated"] or len(near) != dup["pairs_below_tolerance"]:
        raise ValueError("incomplete near_pairs evidence: regenerate card with a larger --pair-limit")
    pairs = set()
    for i, j, diff in near:
        if not (type(i) is int and type(j) is int and 0 <= i < j < n
                and math.isfinite(diff) and diff >= 0):
            raise ValueError("invalid near pair in card")
        pairs.add((i, j))
    classes = dup["exact_hash_classes"]
    seen = set()
    for members in classes:
        if (len(members) < 2 or any(type(i) is not int or not 0 <= i < n for i in members)
                or len(set(members)) != len(members) or seen.intersection(members)):
            raise ValueError("invalid exact class in card")
        seen.update(members)
    if (len(pairs) != len(near) or
            sum(math.comb(len(c), 2) for c in classes) != dup["byte_identical_pairs"]):
        raise ValueError("duplicate evidence counts disagree with card")
    return groups, dup


def by_group(groups):
    members = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    return list(members.values())


def whole_units(groups, dup):
    merged = MergedFamilies(groups, max(groups) + 1)
    for members in dup["exact_hash_classes"]:
        for i in members[1:]:
            merged.link(members[0], i)
    for i, j, _ in dup["near_pairs"]:
        merged.link(i, j)
    return by_group(merged.assignments())


def chronological(groups, ratios):
    assignment = {s: [] for s in SPLITS}
    for members in by_group(groups):
        n = len(members)
        # Nearest cumulative cuts, retaining earlier training support in short groups.
        a = min(max(1, math.floor(n * ratios[0] + .5)), max(1, n - 2))
        b = min(max(a + 1, math.floor(n * sum(ratios[:2]) + .5)), n - 1) if n >= 3 else a
        for split, indices in zip(SPLITS, (members[:a], members[a:b], members[b:])):
            assignment[split].extend(indices)
    return assignment


def allocate(units, frames, weights, seed):
    """Allocate large units first, balancing frame deficits globally and per stratum."""
    names = list(weights)
    weights = {k: v / sum(weights.values()) for k, v in weights.items()}
    ordered = list(units)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    local = defaultdict(Counter)
    assigned = {s: [] for s in names}
    seen = 0
    for pos, unit in enumerate(ordered):
        size = len(unit)
        stratum = (tuple(sorted({frames[i].formula for i in unit})), size.bit_length() - 1)
        counts = local[stratum]
        total = sum(counts.values()) + size
        seen += size
        empty = [s for s in names if not assigned[s]]
        choices = empty if len(empty) >= len(ordered) - pos else names
        split = max(choices, key=lambda s: (seen + total) * weights[s]
                    - len(assigned[s]) - counts[s])
        assigned[split].extend(unit)
        counts[split] += size
    return assigned


def composition_holdout(units, frames, weights, groups, seed):
    formulas = {f.formula for f in frames}
    small_li = [f for f in ("Li8", "Li12") if f in formulas]
    choices = ([small_li] if small_li else []) + [[f] for f in sorted(formulas - set(small_li))]
    candidates = []
    best = None
    minimum_train = max(1, math.ceil(len(frames) * weights["valid"]))
    for choice in choices:
        held = {i for i, frame in enumerate(frames) if frame.formula in choice}
        test = []
        remaining = []
        for unit in units:
            if held.isdisjoint(unit):
                remaining.append(unit)
            else:
                test.extend(unit)
        assignment = allocate(remaining, frames, {s: weights[s] for s in SPLITS[:2]}, seed)
        assignment["test"] = test
        sizes = {s: len(v) for s, v in assignment.items()}
        usable = sizes["train"] >= minimum_train and sizes["valid"] > 0
        candidates.append(dict(formulas=choice, matching_frames=len(held), split_sizes=sizes,
                               usable=usable))
        if usable and (best is None or len(held) > best[0]):
            best = len(held), choice, held, assignment
    if best is None:
        raise ValueError(f"no usable composition holdout: {json.dumps(candidates)}")
    _, choice, held, assignment = best
    extra = set(assignment["test"]) - held
    target_groups = {groups[i] for i in held}
    extra_groups = {groups[i] for i in extra}
    return assignment, dict(held_out_formulas=choice, candidates=candidates,
                            minimum_train_frames=minimum_train,
                            test_groups=sorted(target_groups | extra_groups),
                            mixed_groups_moved=sorted(target_groups & extra_groups),
                            collateral_frames=len(extra))


def environment_features(frame):
    cell, _ = cell_and_pbc(frame.header)
    volume = abs(float(np.linalg.det(cell))) if cell is not None else 0
    density = frame.n / volume if volume > 0 else None
    key = first_key(frame.header, [k for k in STRESS_KEYS if k != "virial"])
    pressure = None
    if key:
        tensor = np.array(frame.header[key].split(), dtype=float)
        if tensor.size not in (6, 9) or not np.isfinite(tensor).all():
            raise ValueError(f"invalid stress in {key}")
        diagonal = tensor[:3] if tensor.size == 6 else tensor[::4]
        pressure = abs(float(diagonal.mean()))
    return pressure, density


def tails(features, policy):
    high, low = set(), set()
    p90 = policy["pressure_p90"]
    d90 = policy["number_density_p90"]
    d10 = policy["number_density_p10"]
    for i, (pressure, density) in enumerate(features):
        value, cutoff = (pressure, p90) if p90 is not None else (density, d90)
        if value is None or (d10 is not None and density is None):
            raise ValueError(f"missing environment measurement at frame {i}")
        if value > cutoff:
            high.add(i)
        if d10 is not None and density < d10:
            low.add(i)
    return high, low


def environment_holdout(units, frames, weights, seed, features):
    train_valid = {s: weights[s] for s in SPLITS[:2]}
    provisional = allocate(units, frames, train_valid, seed)
    eligible = sorted(provisional["train"])
    pressures = [features[i][0] for i in eligible]
    densities = [features[i][1] for i in eligible]
    if not eligible or (None in pressures and None in densities):
        raise ValueError("training-eligible pool lacks a complete pressure or density measure")
    policy = dict(threshold_basis="training_eligible_before_tail_removal",
                  percentile_interpolation="linear", training_eligible_indices=eligible,
                  training_eligible_count=len(eligible),
                  calibration_excluded_count=len(frames) - len(eligible),
                  pressure_p90=None, number_density_p90=None, number_density_p10=None)
    if None not in pressures:
        policy["pressure_p90"] = float(np.percentile(pressures, 90))
    else:
        policy["number_density_p90"] = float(np.percentile(densities, 90))
    if None not in densities:
        policy["number_density_p10"] = float(np.percentile(densities, 10))
    high, low = tails(features, policy)
    held = high | low
    test = {i for unit in units if not held.isdisjoint(unit) for i in unit}
    provisional = {s: [i for i in v if i not in test] for s, v in provisional.items()}
    policy["reallocated_survivors"] = not all(provisional.values())
    if policy["reallocated_survivors"]:
        survivors = [unit for unit in units if unit[0] not in test]
        provisional = allocate(survivors, frames, train_valid, seed)
    provisional["test"] = sorted(test)
    policy.update(high_count=len(high), low_density_count=len(low),
                  high_fraction=len(high)/len(frames), low_density_fraction=len(low)/len(frames),
                  eligible_high_fraction=len(high.intersection(eligible))/len(eligible),
                  eligible_low_density_fraction=len(low.intersection(eligible))/len(eligible),
                  excluded_count=len(test), excluded_fraction=len(test)/len(frames),
                  collateral_frames=len(test - held))
    return provisional, policy


def audit_assignment(assignment, regime, groups, duplicates, held=()):
    """Independently check an index partition. Raise with machine-readable leakage evidence."""
    n = len(groups)
    owner = [None] * n
    if set(assignment) != set(SPLITS):
        raise ValueError("expected train, valid and test")
    for s, indices in assignment.items():
        for i in indices:
            if type(i) is not int or not 0 <= i < n or owner[i] is not None:
                raise ValueError(f"invalid or repeated assignment index {i}")
            owner[i] = s
    if None in owner:
        raise ValueError("assignment must cover all frames")
    members = by_group(groups)
    overlap = [groups[u[0]] for u in members if len({owner[i] for i in u}) > 1]
    near = duplicates["near_pairs"]
    exact = duplicates["exact_hash_classes"]
    near_cross = [pair for pair in near if owner[pair[0]] != owner[pair[1]]]
    exact_cross = [c for c in exact if len({owner[i] for i in c}) > 1]
    backward = []
    if regime == "chronological":
        for unit in members:
            order = [SPLITS.index(owner[i]) for i in unit]
            if order[0] != 0 or order != sorted(order):
                backward.append(groups[unit[0]])
    outside = [i for i in held if owner[i] != "test"]
    report = dict(groups_checked=len(members), group_overlap_allowed=regime == "chronological",
                  overlapping_groups=sorted(overlap), overlapping_group_count=len(overlap),
                  temporal_violations=backward, near_pairs_checked=len(near),
                  near_pairs_crossing=len(near_cross), crossing_near_pairs=near_cross,
                  exact_classes_checked=len(exact), exact_classes_crossing=len(exact_cross),
                  crossing_exact_classes=exact_cross, held_out_outside_test=len(outside))
    if near_cross or exact_cross or backward or outside or (overlap and regime != "chronological"):
        raise ValueError(f"leakage: {json.dumps(report, sort_keys=True)}")
    if not all(assignment.values()):
        raise ValueError("split requires nonempty train, valid and test")
    return report


def train_statistics(frames, train):
    per_formula = defaultdict(list)
    energies = []
    for i in train:
        frame = frames[i]
        key = first_key(frame.header, ("energy", "total_energy", "REF_energy", "energy_per_atom"))
        if not key:
            raise ValueError(f"missing training energy at frame {i}")
        value = float(frame.header[key])
        per_atom = value if key == "energy_per_atom" else value / frame.n
        if not math.isfinite(per_atom):
            raise ValueError(f"nonfinite training energy at frame {i}")
        per_formula[frame.formula].append(per_atom)
        energies.append(per_atom)
    refs = {f: float(np.mean(v)) for f, v in per_formula.items()}
    norm = dict(mean=float(np.mean(energies)), std=float(np.std(energies)))
    return (dict(basis="train_only", values=refs), dict(basis="train_only", values=norm))


def publish(out, artifacts):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "split"
        stage.mkdir()
        for name, data in artifacts.items():
            (stage / name).write_bytes(data)
        try:
            stage.rename(out)
        except OSError:
            # An identical repeat (including a concurrent writer) is idempotent.
            if (not out.is_dir() or {p.name for p in out.iterdir()} != set(artifacts)
                    or any((out / k).read_bytes() != v for k, v in artifacts.items())):
                raise ValueError(f"cannot publish split to {out}; use an empty output directory")


def build(dataset, card_path, regime, out, ratios, seed, field):
    data = dataset.read_bytes()
    card_data = card_path.read_bytes()
    card = json.loads(card_data)
    source_hash = digest(data)
    if source_hash != card["original_sha256"]["value"]:
        raise ValueError("dataset SHA-256 differs from card")
    frames = read_frames(data)
    groups, dup = check_card(card, len(frames), field)
    if not frames:
        raise ValueError("empty dataset")
    weights = dict(zip(SPLITS, ratios))
    held = set()
    if regime == "chronological":
        if field != "group_id_merged":
            raise ValueError("chronological requires group_id_merged")
        assignment = chronological(groups, ratios)
        policy = dict(order="file_index", group_overlap="deliberate across train, valid and test")
    else:
        units = whole_units(groups, dup)
        if regime == "grouped":
            assignment = allocate(units, frames, weights, seed)
            policy = dict(strata=["full formula set", "floor(log2(unit frame count))"])
        elif regime == "composition_holdout":
            assignment, policy = composition_holdout(units, frames, weights, groups, seed)
            held = {i for i, f in enumerate(frames) if f.formula in policy["held_out_formulas"]}
        else:
            features = [environment_features(f) for f in frames]
            assignment, policy = environment_holdout(units, frames, weights, seed, features)
            high, low = tails(features, policy)
            held = high | low
    assignment = {s: sorted(assignment[s]) for s in SPLITS}
    leakage = audit_assignment(assignment, regime, groups, dup, held)
    refs, norm = train_statistics(frames, assignment["train"])
    artifacts = {"assignment.json": json_bytes(assignment)}
    summary = {}
    for s, indices in assignment.items():
        artifacts[s + ".extxyz"] = b"".join(frames[i].raw for i in indices)
        group_sizes = Counter(groups[i] for i in indices)
        summary[s] = dict(frames=len(indices), fraction=len(indices)/len(frames),
                          groups=len(group_sizes),
                          group_size_histogram=dict(Counter(group_sizes.values())),
                          compositions=dict(Counter(frames[i].formula for i in indices)))
    manifest = dict(schema_version=1, regime=regime, seed=seed, ratios=weights,
                    builder_sha256=digest(Path(__file__).read_bytes()),
                    dataset_sha256=source_hash, card_sha256=digest(card_data),
                    label_audit_sha256=card.get("audit_sha256", {}).get("value"),
                    structure_count=len(frames), split_field=field,
                    merge_rule=card["grouping"]["merge_rule"],
                    block_structure=card["grouping"]["block_structure"],
                    policy=policy, splits=summary, leakage=leakage,
                    reference_energy_per_atom=refs, energy_per_atom_normalization=norm,
                    checkpoint_selection="valid", frozen_report_once="test",
                    artifact_sha256={k: digest(v) for k, v in artifacts.items()})
    artifacts["manifest.json"] = json_bytes(manifest)
    publish(out, artifacts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--card", required=True, type=Path)
    parser.add_argument("--regime", required=True, choices=REGIMES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ratios", default=".8/.1/.1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-field", choices=("group_id_merged", "group_id"),
                        default="group_id_merged")
    args = parser.parse_args(argv)
    try:
        ratios = tuple(float(s) for s in args.ratios.split("/"))
        if (len(ratios) != 3 or not all(0 < r < 1 for r in ratios)
                or not math.isclose(sum(ratios), 1)):
            raise ValueError("--ratios requires three positive fractions summing to one")
        build(args.dataset, args.card, args.regime, args.out, ratios, args.seed, args.split_field)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
