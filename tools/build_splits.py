"""Build and audit PLAN §6.2 extxyz splits using a digest-bound registry card."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
from itertools import combinations, islice
import json
import math
from pathlib import Path
import platform
import random
import sys
import tempfile
from typing import Optional

import ase
import numpy as np
from ase.formula import Formula

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_labels import columns, first_key, header_fields, FORCE_KEYS, STRESS_KEYS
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
    counts: dict
    forces: Optional[np.ndarray]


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
        counts = Counter(species)
        formula = Formula.from_dict(counts).format("hill")
        frames.append(Frame(b"".join([line, comment, *rows]), header, formula, n, counts,
                            arrays.get(first_key(arrays, FORCE_KEYS))))
    return frames


def required(mapping, path):
    value = mapping
    for name in path.split("."):
        if not isinstance(value, dict) or name not in value:
            raise ValueError(f"missing card field {path}; regenerate with tools/dataset_card.py")
        value = value[name]
    return value


def check_card(card, n, field):
    if required(card, "schema_version") != 1 or required(card, "structure_count") != n:
        raise ValueError("card schema or frame count mismatch")
    for key in ("group_id", "group_id_merged"):
        groups = required(card, "grouping." + key)
        if len(groups) != n or any(type(g) is not int or not 0 <= g < n for g in groups):
            raise ValueError(f"invalid grouping.{key} vector")
    families = {}
    for g, m in zip(card["grouping"]["group_id"], card["grouping"]["group_id_merged"]):
        if families.setdefault(g, m) != m:
            raise ValueError(f"grouping.group_id {g} spans merged families; regenerate the dataset card")
    for key in ("grouping.merge_rule", "grouping.block_structure", "duplicates.exact_hash_classes",
                "duplicates.byte_identical_pairs"):
        required(card, key)
    dup = card["duplicates"]
    for key, count in (("near_pairs", "pairs_below_tolerance"),
                       ("cross_size_pairs", "cross_size_pairs_below_tolerance")):
        triples = required(card, "duplicates." + key)
        truncated = required(card, f"duplicates.{key}_truncated")
        if truncated or len(triples) != required(card, "duplicates." + count):
            raise ValueError(f"incomplete {key} evidence; regenerate card with a larger --pair-limit")
        pairs = set()
        for i, j, diff in triples:
            if not (type(i) is int and type(j) is int and 0 <= i < j < n
                    and math.isfinite(diff) and diff >= 0 and (i, j) not in pairs):
                raise ValueError(f"invalid or repeated pair in duplicates.{key}")
            pairs.add((i, j))
    classes = dup["exact_hash_classes"]
    seen = set()
    for members in classes:
        if (len(members) < 2 or any(type(i) is not int or not 0 <= i < n for i in members)
                or len(set(members)) != len(members) or seen.intersection(members)):
            raise ValueError("invalid exact class in card")
        seen.update(members)
    if sum(math.comb(len(c), 2) for c in classes) != dup["byte_identical_pairs"]:
        raise ValueError("duplicate evidence counts disagree with card")
    return card["grouping"][field], dup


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
    for i, j, _ in dup["near_pairs"] + dup["cross_size_pairs"]:
        merged.link(i, j)
    return by_group(merged.assignments())


def multi_base_families(groups, merged):
    return [u for u in by_group(merged) if len({groups[i] for i in u}) > 1]


def chronological(groups, ratios, merged, dup):
    rank = [0] * len(groups)
    predecessors = [[] for _ in groups]
    for members in by_group(groups):
        n = len(members)
        # Nearest cumulative cuts, retaining earlier training support in short groups.
        a = min(max(1, math.floor(n * ratios[0] + .5)), max(1, n - 2))
        b = min(max(a + 1, math.floor(n * sum(ratios[:2]) + .5)), n - 1) if n >= 3 else a
        for i in members[a:b]:
            rank[i] = 1
        for i in members[b:]:
            rank[i] = 2
        for earlier, later in zip(members, members[1:]):
            predecessors[later].append(earlier)

    # v1 stores merged membership, not every underlying merge edge. A joined
    # family contains a first snapshot of a base run, which must stay in train.
    for family in multi_base_families(groups, merged):
        for i in family:
            rank[i] = 0
    for unit in whole_units(list(range(len(groups))), dup):
        anchor = unit[0]
        for i in unit[1:]:
            predecessors[anchor].append(i)
            predecessors[i].append(anchor)
    # Earlier labels propagate across equality links and back through each run.
    # This moves only boundaries forced earlier by the constraints.
    for level in (0, 1):
        pending = [i for i, r in enumerate(rank) if r == level]
        while pending:
            for i in predecessors[pending.pop()]:
                if rank[i] > level:
                    rank[i] = level
                    pending.append(i)
    assignment = {s: [] for s in SPLITS}
    for i, r in enumerate(rank):
        assignment[SPLITS[r]].append(i)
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


def energy_label(frame):
    key = first_key(frame.header, ("energy", "total_energy", "REF_energy", "energy_per_atom", "free_energy"))
    if key is None:
        raise ValueError("missing energy required for E/atom statistics")
    value = float(frame.header[key])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {key}")
    return key, value, value if key == "energy_per_atom" else value / frame.n


def quotas(n, weights):
    total = sum(weights.values())
    return {s: math.floor(n * w / total + .5) for s, w in weights.items() if s != "train"}


def stratified_allocate(units, frames, weights, seed):
    """Fill held-out quotas with whole units in frame-weighted energy-rank strata."""
    n = sum(map(len, units))
    targets = quotas(n, weights)
    rng = random.Random(seed)
    ordered = []
    for unit in units:
        densities = [environment_features(frames[i], False)[1] for i in unit]
        known = [d for d in densities if d is not None]
        ordered.append((np.mean([energy_label(frames[i])[2] for i in unit]),
                        np.mean(known) if known else math.inf, rng.random(), unit))
    ordered.sort()
    # The midpoint of a unit in the ordered frame population determines its quintile.
    # Oversized groups contribute to the desired distribution even when forced to train.
    before = 0
    mass = Counter()
    pool = {}
    class_mass = Counter()
    for _, _, _, unit in ordered:
        size = len(unit)
        stratum = min(4, (5 * (2*before + size)) // (2*n))
        before += size
        mass[stratum] += size
        category = (tuple(sorted({frames[i].formula for i in unit})), size.bit_length()-1)
        class_mass[category] += size
        pool[unit[0]] = (unit, stratum, category, rng.random())
    assigned = {s: [] for s in weights}
    used = {s: Counter() for s in targets}
    used_class = {s: Counter() for s in targets}
    stalled = set()
    while True:
        pending = [s for s, target in targets.items() if len(assigned[s]) < target and s not in stalled]
        if not pending:
            break
        role = min(pending, key=lambda s: len(assigned[s]) / targets[s])
        target = targets[role]
        remaining = target - len(assigned[role])
        limit = min(remaining, target // 5)
        deficit = {k: target * count/n - used[role][k] for k, count in mass.items()}
        candidates = (entry for entry in pool.values() if len(entry[0]) <= limit)
        # Largest fitting unit within its energy budget first. If the remaining
        # strata cannot meet that budget, still honour the hard role quota.
        def priority(item):
            unit, k, category, tie = item
            class_deficit = target * class_mass[category]/n - used_class[role][category]
            return (len(unit) <= deficit[k], len(unit), deficit[k], class_deficit, tie)
        choice = max(candidates, key=priority, default=None)
        if choice is None:
            stalled.add(role)
            continue
        unit, k, category, _ = choice
        del pool[unit[0]]
        assigned[role].extend(unit)
        used[role][k] += len(unit)
        used_class[role][category] += len(unit)
    assigned["train"] = [i for unit, _, _, _ in pool.values() for i in unit]
    return assigned


def candidate_formulas(card, requested, target):
    entries = required(card, "compositions")
    counts = {}
    for entry in entries:
        if not isinstance(entry, dict) or not {"counts", "frames"}.issubset(entry):
            raise ValueError("missing compositions[].counts or .frames; regenerate the dataset card")
        counts[Formula.from_dict(entry["counts"]).format("hill")] = entry["frames"]
    if requested:
        choices = [item.split("+") for item in requested]
        unknown = set(f for choice in choices for f in choice) - counts.keys()
        if unknown:
            raise ValueError(f"unknown candidate formulas: {sorted(unknown)}")
        return choices
    ordered = sorted(counts, key=lambda f: (counts[f], len(Formula(f)), f))
    rare = [f for f in ordered if counts[f] < target]
    if len(rare) == len(ordered):
        return [[f] for f in ordered]
    return ([rare] if rare else []) + [[f] for f in ordered if f not in rare]


def design_for(formulas, elements):
    return np.array([[counts.get(el, 0) for el in elements] for counts in formulas], dtype=float)


def unsupported_formulas(frames, assignment):
    # A test composition has a unique fitted reference iff its stoichiometry
    # belongs to the row space of the training design, even for deficient rank.
    counts = {frame.formula: frame.counts for frame in frames}
    elements = sorted({el for comp in counts.values() for el in comp})
    training = sorted({frames[i].formula for i in assignment["train"]})
    scored = {frames[i].formula for s in ("valid", "test") for i in assignment[s]}
    if not training:
        return sorted(scored)
    design = design_for([counts[f] for f in training], elements)
    rank = np.linalg.matrix_rank(design)
    return sorted(f for f in scored - set(training)
                  if np.linalg.matrix_rank(np.vstack([design, design_for([counts[f]], elements)])) > rank)


def composition_holdout(units, frames, weights, groups, seed, choices, minimum_train):
    candidates = []
    best = None
    for choice in choices:
        held = {i for i, frame in enumerate(frames) if frame.formula in choice}
        test = []
        remaining = []
        for unit in units:
            if held.isdisjoint(unit):
                remaining.append(unit)
            else:
                test.extend(unit)
        train_valid = {s: weights[s] for s in SPLITS[:2]}
        reasons = []
        # Holdout membership is fixed before stratifying the remaining frames.
        if any(len(u)*5 > len(test) for u in units if not held.isdisjoint(u)):
            reasons.append("test_group_share")
        assignment = stratified_allocate(remaining, frames, train_valid, seed)
        if len(assignment["valid"]) != quotas(len(frames) - len(test), train_valid)["valid"]:
            reasons.append("valid_frame_quota")
        assignment["test"] = test
        sizes = {s: len(v) for s, v in assignment.items()}
        collateral = len(test) - len(held)
        if sizes["train"] < minimum_train:
            reasons.append("training_floor")
        if not sizes["valid"]:
            reasons.append("empty_validation")
        if collateral > len(held):
            reasons.append("collateral_exceeds_matching")
        unsupported = unsupported_formulas(frames, assignment)
        if unsupported:
            reasons.append("unsupported_reference")
        usable = not reasons
        candidates.append(dict(formulas=choice, matching_frames=len(held), split_sizes=sizes,
                               collateral_frames=collateral, usable=usable, rejection_reasons=reasons,
                               unsupported_formulas=unsupported))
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


def stress_components(frame):
    key = first_key(frame.header, [k for k in STRESS_KEYS if k != "virial"])
    if key is None:
        return None
    tensor = np.array(frame.header[key].split(), dtype=float)
    if tensor.size not in (6, 9) or not np.isfinite(tensor).all():
        raise ValueError(f"invalid stress in {key}")
    return tensor if tensor.size == 6 else tensor[[0, 4, 8, 5, 2, 1]]


def environment_features(frame, pressure_axis):
    cell, _ = cell_and_pbc(frame.header)
    volume = abs(float(np.linalg.det(cell))) if cell is not None else 0
    density = frame.n / volume if volume > 0 else None
    stress = stress_components(frame) if pressure_axis else None
    pressure = abs(float(stress[:3].mean())) if stress is not None else None
    return pressure, density


def tails(features, policy):
    high, low = set(), set()
    pressure_axis = policy["upper_axis"] == "pressure"
    cutoff = policy["pressure_p90"] if pressure_axis else policy["number_density_p90"]
    d10 = policy["number_density_p10"]
    for i, (pressure, density) in enumerate(features):
        value = pressure if pressure_axis else density
        if value is None or (d10 is not None and density is None):
            raise ValueError(f"requested environment axis unavailable at frame {i}")
        if value > cutoff:
            high.add(i)
        if d10 is not None and density < d10:
            low.add(i)
    if not high or (d10 is not None and not low):
        missing = "upper" if not high else "low-density"
        raise ValueError(f"requested {missing} tail is empty at its training-eligible cutoff")
    return high, low


def environment_holdout(units, frames, weights, seed, features, upper, low_density):
    train_valid = {s: weights[s] for s in SPLITS[:2]}
    provisional = allocate(units, frames, train_valid, seed)
    eligible = sorted(provisional["train"])
    pressures = [features[i][0] for i in eligible]
    densities = [features[i][1] for i in eligible]
    if not eligible:
        raise ValueError("empty training-eligible environment calibration pool")
    upper_values = pressures if upper == "pressure" else densities
    if None in upper_values or (low_density and None in densities):
        raise ValueError("requested environment axis unavailable in training-eligible pool")
    policy = dict(threshold_basis="training_eligible_before_tail_removal", upper_axis=upper,
                  lower_axis="density" if low_density else None,
                  percentile_interpolation="linear", training_eligible_indices=eligible,
                  training_eligible_count=len(eligible), calibration_excluded_count=len(frames)-len(eligible),
                  threshold_units={"pressure_p90": "eV/A^3", "number_density_p90": "atoms/A^3",
                                   "number_density_p10": "atoms/A^3"},
                  pressure_p90=None, number_density_p90=None, number_density_p10=None)
    policy["pressure_p90" if upper == "pressure" else "number_density_p90"] = float(
        np.percentile(upper_values, 90))
    if low_density:
        policy["number_density_p10"] = float(np.percentile(densities, 10))
    high, low = tails(features, policy)
    held = high | low
    excluded = {i for unit in units if not held.isdisjoint(unit) for i in unit}
    provisional = {s: [i for i in v if i not in excluded] for s, v in provisional.items()}
    policy["reallocated_survivors"] = not all(provisional.values())
    if policy["reallocated_survivors"]:
        survivors = [unit for unit in units if unit[0] not in excluded]
        provisional = allocate(survivors, frames, train_valid, seed)
    provisional["test"] = sorted(held)
    provisional["quarantine"] = sorted(excluded - held)
    policy.update(high_count=len(high), low_density_count=len(low),
                  high_fraction=len(high)/len(frames), low_density_fraction=len(low)/len(frames),
                  eligible_high_fraction=len(high.intersection(eligible))/len(eligible),
                  eligible_low_density_fraction=len(low.intersection(eligible))/len(eligible),
                  excluded_count=len(excluded), excluded_fraction=len(excluded)/len(frames),
                  collateral_frames=len(excluded - held))
    return provisional, policy


def cross_size_evidence(owner, triples, names):
    counts = {f"{a}-{b}": 0 for a, b in combinations(names, 2)}
    within = {f"{s}-{s}": 0 for s in names}
    cross = []
    touched = {s: set() for s in names}
    for i, j, diff in triples:
        left, right = owner[i], owner[j]
        if left != right:
            a, b = sorted((left, right), key=names.index)
            counts[f"{a}-{b}"] += 1
            cross.append([i, j, diff])
            touched[left].add(i)
            touched[right].add(j)
        else:
            within[f"{left}-{right}"] += 1
    return dict(cross_size_pairs_checked=len(triples),
                cross_size_zero_diff_pairs=sum(d == 0 for _, _, d in triples),
                cross_size_pairs_crossing=len(cross), crossing_cross_size_pairs=cross,
                cross_size_zero_diff_crossing=sum(d == 0 for _, _, d in cross),
                cross_size_crossings_by_split_pair=counts, cross_size_pairs_by_split_pair={**within, **counts},
                cross_size_affected_frames={s: len(v) for s, v in touched.items()})


def audit_assignment(assignment, regime, groups, duplicates, held=(), merged=None, minimum_train=None,
                     targets=None, defer_guards=False):
    """Independently check the partition, duplicate links, holdout and temporal order."""
    n = len(groups)
    owner = [None] * n
    environment = regime == "environment_ood"
    names = SPLITS + (("quarantine",) if environment else ())
    if set(assignment) != set(names):
        raise ValueError(f"expected splits {names}")
    for s, indices in assignment.items():
        for i in indices:
            if type(i) is not int or not 0 <= i < n or owner[i] is not None:
                raise ValueError(f"invalid or repeated assignment index {i}")
            owner[i] = s
    if None in owner:
        raise ValueError("assignment must cover all frames")
    members = by_group(groups)
    overlap = []
    shared_quarantine = []
    held = set(held)
    for unit in members:
        roles = {owner[i] for i in unit}
        if environment and roles == {"test", "quarantine"}:
            shared_quarantine.append(groups[unit[0]])
        elif len(roles) > 1:
            overlap.append(groups[unit[0]])
    cross = cross_size_evidence(owner, duplicates["cross_size_pairs"], names)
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
    merged_cross = []
    if regime == "chronological" and merged is not None:
        merged_cross = [merged[u[0]] for u in multi_base_families(groups, merged)
                        if len({owner[i] for i in u}) > 1]
    outside = [i for i in held if owner[i] != "test"]
    impure, orphan, extra = set(), set(), set()
    if regime == "composition_holdout":
        required_test = {i for unit in whole_units(groups, duplicates) if held.intersection(unit) for i in unit}
        extra = required_test.symmetric_difference(assignment["test"])
    if environment:
        impure = set(assignment["test"]) - held
        touched = {i for unit in whole_units(groups, duplicates) if held.intersection(unit) for i in unit}
        orphan = set(assignment["quarantine"]) ^ (touched - held)
    report = dict(groups_checked=len(members), group_overlap_allowed=regime == "chronological",
                  overlapping_groups=sorted(overlap), overlapping_group_count=len(overlap),
                  test_quarantine_shared_groups=sorted(shared_quarantine),
                  temporal_violations=backward, near_pairs_checked=len(near),
                  near_pairs_crossing=len(near_cross), crossing_near_pairs=near_cross,
                  exact_classes_checked=len(exact), exact_classes_crossing=len(exact_cross),
                  crossing_exact_classes=exact_cross, held_out_outside_test=len(outside),
                  non_tail_test_frames=len(impure), misplaced_quarantine_frames=len(orphan),
                  composition_test_closure_mismatch=len(extra),
                  crossing_multi_base_families=merged_cross, **cross)
    if minimum_train is not None:
        report["selection_guards"] = selection_guards(assignment, groups, minimum_train, regime, duplicates, targets)
    if (near_cross or exact_cross or cross["cross_size_pairs_crossing"] or backward or outside
            or impure or orphan or extra or merged_cross or (overlap and regime != "chronological")):
        raise ValueError(f"leakage: {json.dumps(report, sort_keys=True)}")
    populated = all(assignment[s] for s in SPLITS)
    if (minimum_train is not None and report["selection_guards"]["violations"]
            and not (defer_guards and populated)):
        raise ValueError(f"selection guards: {json.dumps(report, sort_keys=True)}")
    if not populated:
        raise ValueError("split requires nonempty train, valid and test")
    return report


def train_statistics(frames, train):
    per_formula = defaultdict(list)
    energies, total_energies, counts = [], [], []
    force_samples, stress_samples = [], []
    keys = Counter()
    for i in train:
        frame = frames[i]
        key, value, per_atom = energy_label(frame)
        keys[key] += 1
        counts.append(frame.counts)
        total_energies.append(value * frame.n if key == "energy_per_atom" else value)
        per_formula[frame.formula].append(per_atom)
        energies.append(per_atom)
        if frame.forces is not None:
            if frame.forces.shape != (frame.n, 3) or not np.isfinite(frame.forces).all():
                raise ValueError(f"invalid forces at training frame {i}")
            force_samples.append(frame.forces)
        stress = stress_components(frame)
        if stress is not None:
            stress_samples.append(stress)

    elements = sorted({el for comp in counts for el in comp})
    design = design_for(counts, elements)
    mu, _, rank, _ = np.linalg.lstsq(design, total_energies, rcond=None)
    residual = design @ mu - total_energies
    refs = {f: float(np.mean(v)) for f, v in per_formula.items()}
    norm = dict(mean=float(np.mean(energies)), std=float(np.std(energies)))
    force_rms = (np.sqrt(np.mean(np.concatenate(force_samples)**2, axis=0)).tolist()
                 if force_samples else None)
    stress_stats = dict(mean=None, std=None)
    if stress_samples:
        stress_stats = dict(mean=np.mean(stress_samples, axis=0).tolist(),
                            std=np.std(stress_samples, axis=0).tolist())
    return dict(
        elemental_reference=dict(basis="train_only", values=dict(zip(elements, mu.tolist())),
                                 elements=elements, units="eV/atom", energy_keys=dict(keys),
                                 frame_count=len(train), design_rank=int(rank),
                                 residual_rms=float(np.sqrt(np.mean(residual**2))), residual_units="eV/frame"),
        reference_energy_per_atom=dict(basis="train_only", values=refs, units="eV/atom", energy_keys=dict(keys)),
        energy_per_atom_normalization=dict(basis="train_only", values=norm, units="eV/atom"),
        force_rms=dict(basis="train_only", values=force_rms, units="eV/A", components=["x", "y", "z"],
                       frame_count=len(force_samples), atom_count=sum(map(len, force_samples))),
        stress_statistics=dict(basis="train_only", values=stress_stats, units="eV/A^3",
                               components=["xx", "yy", "zz", "yz", "xz", "xy"], frame_count=len(stress_samples)))


def distribution(values, units):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return dict(count=0, units=units, mean=None, std=None, quantiles=None)
    constant = values.min() == values.max()
    return dict(count=values.size, units=units,
                mean=float(values[0] if constant else values.mean()),
                std=0. if constant else float(values.std()),
                quantiles=np.percentile(values, [5, 25, 50, 75, 95]).tolist())


def split_statistics(frames):
    density, forces = [], []
    for frame in frames:
        d = environment_features(frame, False)[1]
        if d is not None:
            density.append(d)
        if frame.forces is not None:
            if frame.forces.shape != (frame.n, 3) or not np.isfinite(frame.forces).all():
                raise ValueError("expected three finite force components per labelled atom")
            forces.append(np.abs(frame.forces).ravel())
    return dict(frames=len(frames), atom_count_histogram=dict(Counter(f.n for f in frames)),
                energy_per_atom=distribution([energy_label(f)[2] for f in frames], "eV/atom"),
                number_density=distribution(density, "atoms/A^3"),
                abs_force_component=distribution(np.concatenate(forces) if forces else [], "eV/A"))


def representativeness(parts, mode):
    stats = {s: split_statistics(part) for s, part in parts.items()}
    train = stats["train"]["energy_per_atom"]
    comparisons = {}
    for s in SPLITS[1:]:
        data = stats[s]["energy_per_atom"]
        delta = data["mean"] - train["mean"]
        ratio = data["std"] / train["std"] if train["std"] > 0 else None
        reasons = []
        if abs(delta) > .1:
            reasons.append("mean_difference")
        if (ratio is None and data["std"] > 0) or (ratio is not None and not .5 <= ratio <= 2.):
            reasons.append("std_ratio")
        comparisons[s] = dict(mean_difference_eV_atom=delta, std_ratio=ratio, violations=reasons)
        if ratio is None:
            comparisons[s]["std_ratio_reason"] = "zero train spread; passes only for zero held-out spread"
    return dict(splits=stats, mode=mode, comparisons=comparisons, percentiles=[5, 25, 50, 75, 95],
                max_abs_mean_difference_eV_atom=.1, std_ratio_range=[.5, 2.])


def report_only(directory):
    parts = {s: read_frames((directory / (s + ".extxyz")).read_bytes()) for s in SPLITS}
    if not all(parts.values()):
        raise ValueError("report requires nonempty train, valid and test")
    print(json.dumps(representativeness(parts, "report_only"), sort_keys=True, allow_nan=False))


def horizon_distribution(assignment, groups):
    test, train = set(assignment["test"]), set(assignment["train"])
    horizons = []
    for unit in by_group(groups):
        last = None
        for i in unit:
            if i in train:
                last = i
            elif i in test:
                horizons.append(i - last)  # temporal audit has verified earlier support
    q1, median, q3 = np.percentile(horizons, [25, 50, 75])
    return dict(units="file-index steps", count=len(horizons), histogram=dict(Counter(horizons)),
                min=min(horizons), q1=q1, median=median, q3=q3, max=max(horizons))


def selection_guards(assignment, groups, minimum_train, regime, duplicates, targets):
    sizes = {s: len(v) for s, v in assignment.items()}
    evidence = dict(minimum_train_frames=minimum_train, sizes=sizes, count_units="frames")
    reasons = []
    if sizes["train"] < minimum_train:
        reasons.append("training_floor")
    if targets is not None:
        evidence["heldout_frame_quotas"] = targets
        reasons.extend(s + "_frame_quota" for s, target in targets.items() if sizes[s] != target or not target)
    if regime != "environment_ood":
        unit_ids = groups
        if regime != "chronological":
            unit_ids = {i: u[0] for u in whole_units(groups, duplicates) for i in u}
        evidence["maximum_heldout_group_share"] = .2
        evidence["largest_group_share"] = {}
        for role in SPLITS[1:]:
            counts = Counter(unit_ids[i] for i in assignment[role])
            largest = max(counts.values(), default=0)
            evidence["largest_group_share"][role] = largest / sizes[role] if sizes[role] else None
            if largest * 5 > sizes[role]:
                reasons.append(role + "_group_share")
    else:
        test_counts = Counter(groups[i] for i in assignment["test"])
        largest = max(test_counts.values(), default=0)
        share = largest / sizes["test"] if sizes["test"] else 0
        evidence.update(maximum_test_group_share=.25, largest_test_group_share=share,
                        share_units="fraction of scored test frames",
                        largest_test_groups=sorted(g for g, n in test_counts.items() if n == largest))
        if share > .25:
            reasons.append("test_group_share")
    evidence["violations"] = reasons
    return evidence


def read_assignment(path):
    data = json.loads(path.read_bytes())
    if "assignment" in data:
        return data["assignment"]
    if "splits" in data:
        if not all("indices" in v for v in data["splits"].values()):
            raise ValueError("manifest lacks frame indices; supply its assignment.json")
        return {s: v["indices"] for s, v in data["splits"].items()}
    return data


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


def build(dataset, card_path, regime, out, ratios, seed, field, candidates=None,
          upper="density", low_density=True, audit_path=None, allow_unrepresentative=False):
    data = dataset.read_bytes()
    card_data = card_path.read_bytes()
    card = json.loads(card_data)
    source_hash = digest(data)
    if source_hash != required(card, "original_sha256.value"):
        raise ValueError("dataset SHA-256 differs from card")
    frames = read_frames(data)
    field = field or ("group_id" if regime == "chronological" else "group_id_merged")
    groups, dup = check_card(card, len(frames), field)
    if not frames:
        raise ValueError("empty dataset")
    weights = dict(zip(SPLITS, ratios))
    held = set()
    minimum_train = math.ceil(.5 * weights["train"] * len(frames))
    merged = card["grouping"]["group_id_merged"]
    if regime == "chronological":
        if field != "group_id":
            raise ValueError("chronological requires base group_id")
        assignment = chronological(groups, ratios, merged, dup)
        policy = dict(order="file_index", time_proxy="File order is a proxy for time within a base group.",
                      group_overlap="deliberate within base runs",
                      merged_link_rule="Keep every merged family spanning multiple base groups together.")
    else:
        units = whole_units(groups, dup)
        if regime == "grouped":
            assignment = None if audit_path else stratified_allocate(units, frames, weights, seed)
            policy = dict(strata=["frame-weighted quintile of unit mean E/atom", "full formula set",
                                  "floor(log2(unit frame count))"],
                          rank_tiebreak="mean available number density, then seed")
        elif regime == "composition_holdout":
            choices = candidate_formulas(card, candidates, weights["test"] * len(frames))
            assignment, policy = composition_holdout(units, frames, weights, groups, seed, choices, minimum_train)
            held = {i for i, f in enumerate(frames) if f.formula in policy["held_out_formulas"]}
        else:
            features = [environment_features(f, upper == "pressure") for f in frames]
            assignment, policy = environment_holdout(units, frames, weights, seed, features, upper, low_density)
            high, low = tails(features, policy)
            held = high | low
    if audit_path:
        assignment = read_assignment(audit_path)
    assignment = {s: sorted(v) for s, v in assignment.items()}
    targets = None
    if regime == "grouped":
        targets = quotas(len(frames), weights)
    elif regime == "composition_holdout":
        targets = quotas(len(frames) - len(assignment["test"]), {s: weights[s] for s in SPLITS[:2]})
    leakage = audit_assignment(assignment, regime, groups, dup, held, merged, minimum_train, targets,
                               defer_guards=regime != "environment_ood")
    guards = leakage.pop("selection_guards")
    evidence = None
    if regime != "environment_ood":
        mode = ("composition_ood_report_only" if regime == "composition_holdout" else
                "override" if allow_unrepresentative else "enforced")
        evidence = representativeness({s: [frames[i] for i in assignment[s]] for s in SPLITS}, mode)
        if guards["violations"]:
            diagnostic = dict(selection_guards=guards, representativeness=evidence)
            raise ValueError(f"selection guards: {json.dumps(diagnostic, sort_keys=True)}")
        if mode == "enforced" and any(c["violations"] for c in evidence["comparisons"].values()):
            raise ValueError(f"unrepresentative split: {json.dumps(evidence, sort_keys=True)}")
    unsupported = unsupported_formulas(frames, assignment)
    if unsupported:
        raise ValueError(f"training elemental reference cannot identify scored formulas: {unsupported}")
    if audit_path:
        print(json.dumps(dict(leakage=leakage, guards=guards, representativeness=evidence), sort_keys=True))
        return
    if regime == "chronological":
        policy["test_horizon"] = horizon_distribution(assignment, groups)
    stats = train_statistics(frames, assignment["train"])
    artifacts = {"assignment.json": json_bytes(assignment)}
    summary = {}
    for s, indices in assignment.items():
        artifacts[s + ".extxyz"] = b"".join(frames[i].raw for i in indices)
        group_sizes = Counter(groups[i] for i in indices)
        summary[s] = dict(frames=len(indices), fraction=len(indices)/len(frames),
                          groups=len(group_sizes),
                          group_size_histogram=dict(Counter(group_sizes.values())),
                          compositions=dict(Counter(frames[i].formula for i in indices)))
    manifest = dict(schema_version=2, regime=regime, seed=seed, ratios=weights,
                    builder_sha256=digest(Path(__file__).read_bytes()),
                    dataset_sha256=source_hash, card_sha256=digest(card_data),
                    label_audit_sha256=card.get("audit_sha256", {}).get("value"),
                    structure_count=len(frames), split_field=field,
                    merge_rule=card["grouping"]["merge_rule"],
                    block_structure=card["grouping"]["block_structure"],
                    policy=policy, splits=summary, leakage=leakage,
                    assignment=assignment, selection_guards=guards, **stats,
                    selected_on_label_values=(regime in ("grouped", "composition_holdout") or
                                              (regime == "environment_ood" and upper == "pressure")),
                    quarantine_role="neither trained nor scored" if regime == "environment_ood" else None,
                    tool_sha256={name: digest(Path(__file__).with_name(name).read_bytes())
                                 for name in ("dataset_card.py", "audit_labels.py")},
                    versions=dict(python=platform.python_version(), numpy=np.__version__, ase=ase.__version__),
                    checkpoint_selection="valid", frozen_report_once="test",
                    artifact_sha256={k: digest(v) for k, v in artifacts.items()})
    if evidence is not None:
        manifest["representativeness"] = evidence
    artifacts["manifest.json"] = json_bytes(manifest)
    publish(out, artifacts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="source extxyz or built split directory with --report-only")
    parser.add_argument("--card", type=Path)
    parser.add_argument("--regime", choices=REGIMES)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--report-only", action="store_true", help="measure existing split files")
    parser.add_argument("--allow-unrepresentative", action="store_true", help="override only E/atom thresholds")
    destination.add_argument("--out", type=Path)
    destination.add_argument("--audit-assignment", type=Path, help="check an existing assignment without publishing")
    parser.add_argument("--candidate", action="append", help="repeat per holdout, e.g. Li8+Li12")
    parser.add_argument("--upper-axis", choices=("density", "pressure"), default="density")
    parser.add_argument("--no-low-density", action="store_true", help="request only the upper tail")
    parser.add_argument("--ratios", default=".8/.1/.1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-field", choices=("group_id_merged", "group_id"))
    args = parser.parse_args(argv)
    try:
        if args.report_only:
            return report_only(args.dataset)
        if not (args.card and args.regime):
            parser.error("build or audit requires dataset, --card and --regime")
        ratios = tuple(float(s) for s in args.ratios.split("/"))
        if (len(ratios) != 3 or not all(0 < r < 1 for r in ratios)
                or not math.isclose(sum(ratios), 1)):
            raise ValueError("--ratios requires three positive fractions summing to one")
        build(args.dataset, args.card, args.regime, args.out, ratios, args.seed, args.split_field,
              args.candidate, args.upper_axis, not args.no_low_density, args.audit_assignment, args.allow_unrepresentative)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
