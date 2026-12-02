"""Generate a deterministic registry card from the contents of an extxyz file."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, islice, product
from math import gcd
import hashlib
import json
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase.cell import Cell
from ase.neighborlist import primitive_neighbor_list
from ase.data import chemical_symbols
from ase.geometry.geometry import general_find_mic
from src.data_pipeline import _sha256
from tools.audit_labels import columns, first_key, FORCE_KEYS, header_fields, raw_frames, STRESS_KEYS


META_FIELDS = ("source", "citation", "provenance", "license", "redistribution_status",
               "dft_functional", "pseudopotential", "cutoff", "convergence_settings",
               "temperature", "pressure", "phase")
TRAJECTORY_KEYS = ("trajectory_id", "traj_id", "trajectory", "traj")
TOLERANCE = 0.01
MERGE_TOLERANCE = 0.1
PAIR_LIMIT = 10000
RADIAL_WIDTH = 0.25
RADIAL_BINS = 16
RADIAL_TOLERANCE = 0.05
VOLUME_STEP = 0.05
PBC_FLAGS = {"t": "T", "true": "T", "1": "T", "f": "F", "false": "F", "0": "F"}


def sourced(value, source="file", missing="unavailable"):
    return {"value": value, "source": missing if value is None else source}


def yaml_scalar(token):
    """JSON-style flow values and YAML single-line scalars."""
    if token.startswith(('"', '[', '{')):
        value, end = json.JSONDecoder().raw_decode(token)
        tail = token[end:]
    elif token.startswith("'"):
        quoted = re.match(r"'((?:[^']|'')*)'", token)
        if not quoted:
            raise ValueError(f"unclosed YAML string: {token}")
        value = quoted[1].replace("''", "'")
        tail = token[quoted.end():]
    else:
        plain = re.split(r"\s+#", token, maxsplit=1)[0].strip()
        if not plain or plain.startswith("#") or plain == "~" or plain.lower() == "null":
            return None
        if plain.lower() in ("true", "false"):
            return plain.lower() == "true"
        if plain.startswith(("&", "*", "!", ">", "|", "@", "`")):
            raise ValueError(f"unsupported YAML metadata value: {token}")
        if re.fullmatch(r"[+-]?[0-9]+", plain):
            return int(plain)
        if re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", plain):
            return float(plain)
        return plain
    if tail and not re.fullmatch(r"\s+(?:#.*)?", tail):
        raise ValueError(f"unexpected text after YAML value: {tail}")
    return value


def yaml_mapping(data):
    """Read the block-map/list metadata profile documented in DATASET_REGISTRY."""
    tokens = []
    lines = data.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\r\n")
        i += 1
        indent = len(line) - len(line.lstrip(" "))
        body = line[indent:].rstrip()
        if not body or body.startswith("#") or body in ("---", "..."):
            continue
        if body.startswith("\t"):
            raise ValueError("use spaces for YAML indentation")
        marker = re.fullmatch(r"([\w.-]+:)\s+([|>])(-?)(?:\s+#.*)?", body)
        if marker:
            # Scalar contents are verbatim text, including comment characters.
            content = []
            while i < len(lines) and (not lines[i].strip() or
                                      lines[i].startswith(" " * (indent+1))):
                content.append(lines[i])
                i += 1
            base = next((len(s)-len(s.lstrip(" ")) for s in content if s.strip()), 0)
            if any(s.strip() and not s.startswith(" " * base) for s in content):
                raise ValueError("inconsistent YAML block scalar indentation")
            parts = [s[base:] if s.strip() else "\n" for s in content]
            if marker[2] == ">":
                # Fold adjacent ordinary lines; preserve paragraphs and indented text.
                for j in range(len(parts)-1):
                    left, right = parts[j], parts[j+1]
                    if left.strip() and not left.startswith(" "):
                        if not right.strip():
                            parts[j] = left.rstrip("\n")
                        elif not right.startswith(" "):
                            parts[j] = left.rstrip("\n") + " "
            value = "".join(parts)
            clipped = value.rstrip("\n")
            if marker[3] != "-" and clipped and value.endswith("\n"):
                clipped += "\n"
            body = marker[1] + " " + json.dumps(clipped)
        tokens.append((indent, body))

    def block(i):
        indent, start = tokens[i]
        sequence = start.startswith("- ")
        result = [] if sequence else {}
        while i < len(tokens) and tokens[i][0] == indent:
            line = tokens[i][1]
            i += 1
            if sequence:
                if not line.startswith("- "):
                    raise ValueError("mixed YAML mapping and sequence")
                item = line[2:].strip()
                if not item.startswith(('"', "'", "[", "{")) and re.search(
                        r":(?:\s|$)", re.split(r"\s+#", item, maxsplit=1)[0]):
                    raise ValueError(f"unsupported mapping in YAML sequence: {item}")
                result.append(yaml_scalar(item))
                continue
            match = re.fullmatch(r"([\w.-]+):(?:\s+(.*))?", line)
            if not match or match[1] in result:
                raise ValueError(f"invalid or repeated YAML metadata key: {line}")
            value = match[2]
            if value and not value.startswith("#"):
                result[match[1]] = yaml_scalar(value)
            elif i < len(tokens) and tokens[i][0] > indent:
                result[match[1]], i = block(i)
            else:
                result[match[1]] = None
        return result, i

    if not tokens:
        return {}
    result, end = block(0)
    if end != len(tokens):
        raise ValueError("unexpected YAML indentation")
    return result


def metadata(path):
    if path is None:
        return {}
    data = path.read_text(encoding="utf-8")
    if data.lstrip().startswith("{") or path.suffix.lower() == ".json":
        meta = json.loads(data)
    else:
        meta = yaml_mapping(data)
    if not isinstance(meta, dict):
        raise ValueError("metadata must be a mapping")
    unexpected = set(meta).difference(META_FIELDS)
    if unexpected:
        raise ValueError(f"unknown metadata keys: {sorted(unexpected)}")
    return {k: None if isinstance(v, str) and v.strip().lower() == "unknown" else v
            for k, v in meta.items()}


def summary(values):
    if not values:
        return sourced(None)
    low, median, p99, high = np.percentile(values, [0, 50, 99, 100])
    return sourced(dict(min=low, median=median, p99=p99, max=high))


def cell_and_pbc(header):
    key = first_key(header, ("Lattice", "lattice"))
    cell = None
    if key:
        cell = np.array(header[key].split(), dtype=float).reshape(3, 3)
        if not np.isfinite(cell).all():
            raise ValueError("nonfinite lattice")
    pattern = None
    if "pbc" in header:
        flags = header["pbc"].lower().split()
        if len(flags) == 1:
            flags *= 3
        if len(flags) != 3 or any(v not in PBC_FLAGS for v in flags):
            raise ValueError("expected a scalar or three PBC flags")
        pattern = "".join(PBC_FLAGS[v] for v in flags)
        if "T" in pattern and cell is None:
            raise ValueError("periodic frame without a lattice")
    return cell, pattern


def geometry(arrays, n):
    key = first_key(arrays, ("species", "element", "Z", "numbers"))
    pos = first_key(arrays, ("pos", "positions"))
    if not key or not pos:
        raise ValueError("missing species or positions")
    species = arrays[key]
    if species.shape != (n,):
        raise ValueError("expected one species per atom")
    if key in ("Z", "numbers"):
        if species.dtype.kind != "i" or np.any((species < 1) | (species >= len(chemical_symbols))):
            raise ValueError("invalid atomic number")
        species = [chemical_symbols[z] for z in species]
    else:
        species = species.tolist()
        if any(s not in chemical_symbols for s in species):
            raise ValueError("invalid element symbol")
    xyz = np.asarray(arrays[pos], dtype=float)
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected three finite coordinates per atom")
    # Canonical atom order also makes the species-pair index reusable.
    order = sorted(range(n), key=lambda i: (species[i], *xyz[i]))
    return tuple(species[i] for i in order), xyz[order]


def frame_hash(species, xyz, cell, pbc):
    digest = hashlib.sha256()
    digest.update((" ".join(species) + "|" + str(pbc) + "|").encode("ascii"))
    for numbers in (xyz, cell):
        if numbers is not None:
            # Little-endian binary64, normalizing signed zeros.
            digest.update((numbers + 0.).astype("<f8", copy=False).tobytes())
    return digest.digest()


@lru_cache(maxsize=64)
def pair_indices(species):
    types = {s: k for k, s in enumerate(sorted(set(species)))}
    codes = np.array([types[s] for s in species])
    i, j = np.triu_indices(len(species), k=1)
    channels = codes[i]*len(types) + codes[j]  # atoms are sorted by species
    blocks = [np.flatnonzero(channels == c) for c in np.unique(channels)]
    return i, j, channels, blocks, codes


def reduced_lengths(cell, diagonal):
    if diagonal:
        # Orthogonal vectors in ascending length order are already Niggli reduced.
        lengths = sorted(abs(x) for x in cell.diagonal() if x != 0)
        reduced = np.diag(lengths + [0.] * (3-len(lengths)))
    else:
        reduced, _ = Cell(cell).niggli_reduce()
        reduced = reduced.array
    a, b, c = reduced
    return np.linalg.norm([a, b, c, a+b, a+c, b+c], axis=1)


def radial_counts(species, xyz, cell, periodic, distances, channels, codes, shortest):
    """Directed, species-resolved coordination in shells, per atom of the frame."""
    cutoff = RADIAL_WIDTH * RADIAL_BINS
    ntypes = int(codes[-1]) + 1
    if periodic.any() and shortest < 2*cutoff:
        # Multiple images (including images of the central atom) may lie in range.
        periodic_cell = Cell(np.where(periodic[:, None], cell, 0.)).complete()
        i, j, distances = primitive_neighbor_list("ijd", periodic, periodic_cell, xyz, cutoff)
        channels = np.minimum(codes[i], codes[j])*ntypes + np.maximum(codes[i], codes[j])
        weight = 1
    else:
        # At most one image per neighbour. MIC already gave each unordered pair once.
        weight = 2
    bins = np.floor(np.round(distances, 12)/RADIAL_WIDTH).astype(np.intp)
    keep = bins < RADIAL_BINS
    counts = np.bincount(channels[keep]*RADIAL_BINS + bins[keep],
                         minlength=ntypes*ntypes*RADIAL_BINS)
    return counts * (weight / len(species))


def fingerprints(species, xyz, cell, pbc):
    i, j, channels, blocks, codes = pair_indices(species)
    delta = xyz[i] - xyz[j]
    periodic = np.array([v == "T" for v in (pbc or "FFF")])
    diagonal = cell is not None and np.array_equal(cell, np.diag(cell.diagonal()))
    if periodic.any():
        periodic_cell = np.where(periodic[:, None], cell, 0.)
        if diagonal:
            lengths = cell.diagonal()[periodic]
            if np.any(lengths == 0):
                raise ValueError("periodic axis has zero length")
            delta[:, periodic] -= lengths * np.rint(delta[:, periodic] / lengths)
        elif np.linalg.matrix_rank(periodic_cell) != periodic.sum():
            raise ValueError("periodic lattice vectors must be independent")
    if len(delta) and periodic.any() and not diagonal:
        _, distances = general_find_mic(delta, periodic_cell, pbc=periodic)
    else:
        distances = np.linalg.norm(delta, axis=1)
    features = [np.sort(distances[b]) for b in blocks]
    shortest = 0.
    if cell is not None:
        # Redundant inactive rows need not span a lattice basis. Keep the
        # active sublattice even when the full-cell reduction is undefined.
        if (diagonal or periodic.all() or
                np.linalg.matrix_rank(cell) == np.count_nonzero(cell.any(axis=1))):
            lengths = reduced_lengths(cell, diagonal)
            features.append(lengths)
            shortest = lengths[0]
        if periodic.any() and not periodic.all():
            active_lengths = reduced_lengths(periodic_cell, diagonal)
            features.append(active_lengths)
            shortest = active_lengths[0]
    same = np.concatenate(features) if features else np.empty(0)
    radial = None
    if cell is None or pbc is not None:
        radial = radial_counts(species, xyz, cell, periodic, distances, channels, codes, shortest)
    return same, radial


class PairEvidence:
    def __init__(self, limit):
        self.limit = limit
        self.count = 0
        self.pairs = []

    def add(self, left, right, difference):
        if right is None:
            self.count += len(left)*(len(left)-1)//2
            pairs = combinations(left, 2)
        else:
            self.count += len(left)*len(right)
            pairs = product(left, right) if len(self.pairs) < self.limit else ()
        for a, b in islice(pairs, self.limit-len(self.pairs)):
            self.pairs.append([min(a, b), max(a, b), float(difference)])


class MergedFamilies:
    """Union base groups linked by geometry; assign dense IDs in file order."""
    def __init__(self, ids, count):
        self.ids = ids
        self.parents = list(range(count))

    def root(self, group):
        while self.parents[group] != group:
            self.parents[group] = self.parents[self.parents[group]]
            group = self.parents[group]
        return group

    def link(self, i, j):
        a, b = self.root(self.ids[i]), self.root(self.ids[j])
        if a != b:
            self.parents[max(a, b)] = min(a, b)

    def assignments(self):
        names = {}
        return [names.setdefault(self.root(g), len(names)) for g in self.ids]


def compare_bucket(bucket, evidence, merged, cross_size=False):
    """Search distinct vectors, retain multiplicities, and link every matching class."""
    count = len(bucket)
    sizes = np.fromiter((n for n, _ in bucket), dtype=int)
    matrix = np.frombuffer(b"".join(v for _, v in bucket), dtype=np.float64).reshape(count, -1)
    members = list(bucket.values())
    active = set()

    def connect_members(k):
        if k not in active:
            frames = members[k]
            for f in frames[1:]:
                merged.link(frames[0], f)
            active.add(k)

    if not cross_size:
        for k, frames in enumerate(members):
            if len(frames) > 1:
                evidence.add(frames, None, 0.)
                connect_members(k)
    if count < 2 or (cross_size and sizes.min() == sizes.max()):
        return
    tolerance = RADIAL_TOLERANCE if cross_size else TOLERANCE
    radius = tolerance if cross_size else MERGE_TOLERANCE
    # A match has to pass on the widest coordinate before the full L-infinity test.
    axis = np.ptp(matrix, axis=0).argmax()
    order = np.argsort(matrix[:, axis], kind="stable")
    coordinates = matrix[order, axis]
    ends = np.searchsorted(coordinates, np.nextafter(coordinates + radius, np.inf), side="right")
    for pos, k in enumerate(order):
        candidates = order[pos+1:ends[pos]]
        if cross_size:
            candidates = candidates[sizes[candidates] != sizes[k]]
        if not candidates.size:
            continue
        differences = np.max(np.abs(matrix[candidates] - matrix[k]), axis=1)
        for offset in np.flatnonzero(differences < radius):
            j = candidates[offset]
            connect_members(k)
            connect_members(j)
            merged.link(members[k][0], members[j][0])
            if differences[offset] < tolerance:
                evidence.add(members[k], members[j], differences[offset])


class DuplicateCounts:
    def __init__(self):
        self.hashes = {}
        self.same = defaultdict(dict)
        self.radial = defaultdict(dict)

    def add(self, index, species, xyz, cell, pbc):
        digest = frame_hash(species, xyz, cell, pbc)
        if digest not in self.hashes:
            same, radial = fingerprints(species, xyz, cell, pbc)
            bucket = self.same[species, pbc, cell is not None, same.size]
            same_frames = bucket.setdefault((len(species), same.tobytes()), [])
            lists = [[], same_frames]  # exact hash class, then fingerprint classes
            if radial is not None:
                bucket = self.radial[tuple(sorted(set(species))), pbc, cell is not None]
                lists.append(bucket.setdefault((len(species), radial.tobytes()), []))
            self.hashes[digest] = lists
        for members in self.hashes[digest]:
            members.append(index)

    def report(self, limit, merged):
        classes = [lists[0] for lists in self.hashes.values() if len(lists[0]) > 1]
        exact = sum(len(c)*(len(c)-1)//2 for c in classes)
        near, cross = PairEvidence(limit), PairEvidence(limit)
        for bucket in self.same.values():
            compare_bucket(bucket, near, merged)
        for bucket in self.radial.values():
            compare_bucket(bucket, cross, merged, cross_size=True)
        return {"byte_identical_pairs": exact, "exact_hash_classes": classes,
                "exact_hash": "SHA-256 of canonical species, PBC, positions and cell bytes",
                "pairs_below_tolerance": near.count, "near_only_pairs": near.count-exact,
                "near_pairs": sorted(near.pairs), "near_pairs_truncated": near.count > limit,
                "pair_limit": limit,
                "fingerprint": "Sorted distances by species pair (MIC on declared periodic axes), "
                               "then lengths of Niggli-reduced a,b,c,a+b,a+c,b+c for an independent basis, "
                               "including the active sublattice for mixed PBC",
                "metric": "maximum absolute component difference", "tolerance": TOLERANCE,
                "tolerance_unit": "stored coordinate length unit",
                "cross_size_pairs_below_tolerance": cross.count, "cross_size_pairs": sorted(cross.pairs),
                "cross_size_pairs_truncated": cross.count > limit,
                "cross_size_fingerprint": {
                    "method": "Directed neighbours per atom by unordered species pair and radial bin",
                    "bins": RADIAL_BINS, "bin_width": RADIAL_WIDTH, "cutoff": RADIAL_BINS*RADIAL_WIDTH,
                    "distance_unit": "stored coordinate length unit", "tolerance": RADIAL_TOLERANCE,
                    "metric": "maximum absolute difference in neighbours per atom per bin"}}


def block_structure(groups):
    sizes = [g["size"] for g in groups if g["evidence"].get("rule") == "ordered_family"]
    period = gcd(*sizes) if len(sizes) >= 2 else 1
    if period <= 1:
        # Short runs can obscure a periodic subset. Use a recurring observed
        # size with the most frames at exactly that size, breaking ties downwards.
        histogram = Counter(sizes)
        repeated = [s for s, n in histogram.items() if s > 1 and n >= 2]
        period = max(repeated, key=lambda s: (s*histogram[s], -s), default=0)
    support = [s for s in sizes if period and s % period == 0]
    return {"period": sourced(period or None, "group_sizes"),
            "support_rule": "Untagged base groups whose sizes are multiples of the detected period",
            "eligible_groups": len(sizes), "eligible_frames": sum(sizes),
            "supporting_groups": len(support), "supporting_frames": sum(support)}


class Grouping:
    def __init__(self):
        self.groups = []
        self.ids = []
        self.explicit = {}
        self.previous = None
        self.identifier_frames = 0

    def add(self, header, family, volume):
        key = next((k for k in TRAJECTORY_KEYS if header.get(k, "").strip()), None)
        value = header.get(key)
        group_id = len(self.groups)
        if value:
            self.identifier_frames += 1
            group_id = self.explicit.setdefault((key, value), group_id)
            evidence = {"identifier_key": key, "identifier_value": value}
            self.previous = None
        else:
            evidence = {"rule": "ordered_family"}
            if self.previous is not None:
                last_family, last_vol = self.previous
                if last_family == family and (volume is None or
                        abs(volume - last_vol) <= VOLUME_STEP * max(volume, last_vol)):
                    group_id = self.ids[-1]
            self.previous = (family, volume)
        if group_id == len(self.groups):
            self.groups.append({"group_id": group_id, "size": 0, "evidence": evidence})
        self.ids.append(group_id)
        self.groups[group_id]["size"] += 1

    def report(self, merged):
        ids = merged.assignments()
        sizes = Counter(ids)
        return {"group_id_merged": ids, "group_count_merged": len(sizes),
                "merged_sizes": list(sizes.values()),
                "size_histogram": dict(Counter(g["size"] for g in self.groups)),
                "block_structure": block_structure(self.groups),
                "interpretation": "Heuristic lower bound on correlation. Over-merging is the safe "
                                  "error for split hygiene. Over-splitting can hide leakage.",
                "split_group_field": "group_id_merged",
                "merge_rule": "Transitive union of base groups linked by a same-composition fingerprint "
                              "below the merge tolerance or a qualifying cross-size pair",
                "merge_tolerance": MERGE_TOLERANCE,
                "groups": self.groups, "group_count": len(self.groups), "group_id": self.ids,
                "identifier_frames": self.identifier_frames,
                "trajectory_identifier_present": bool(self.identifier_frames),
                "fallback_rule": "Contiguous frames with equal composition, PBC and cell presence; "
                                 "adjacent volumes differ by at most 5% of the larger volume",
                "max_relative_volume_step": VOLUME_STEP}


class Labels:
    def __init__(self):
        self.ranges = defaultdict(list)
        self.keys = defaultdict(Counter)
        self.max_norm = []
        self.max_component = []

    def record(self, name, key, values, shape):
        if values.shape not in shape or not np.isfinite(values).all():
            raise ValueError(f"invalid shape or nonfinite values for {name}")
        self.keys[name][key] += 1
        self.ranges[name].append((float(values.min()), float(values.max())))

    def add(self, header, arrays, n):
        for name, keys, widths in (
            ("energy", ("energy", "total_energy", "REF_energy"), (1,)),
            ("free_energy", ("free_energy",), (1,)),
            ("energy_per_atom", ("energy_per_atom",), (1,)),
            ("stress", tuple(k for k in STRESS_KEYS if k != "virial"), (6, 9)),
            ("virial", ("virial",), (6, 9)),
        ):
            key = first_key(header, keys)
            if key:
                values = np.array(header[key].split(), dtype=float)
                self.record(name, key, values, [(w,) for w in widths])
        key = first_key(arrays, FORCE_KEYS)
        if key:
            forces = np.asarray(arrays[key], dtype=float)
            self.record("forces", key, forces, [(n, 3)])
            self.max_norm.append(float(np.linalg.norm(forces, axis=1).max()))
            self.max_component.append(float(np.abs(forces).max()))

    def report(self):
        out = {}
        for name in ("energy", "forces", "stress", "free_energy", "energy_per_atom", "virial"):
            ranges = self.ranges[name]
            extent = [min(lo for lo, _ in ranges), max(hi for _, hi in ranges)] if ranges else None
            out[name] = {"frames": len(ranges), "range": sourced(extent),
                         "source_keys": dict(self.keys[name])}
        out["forces"].update(frame_max_norm=summary(self.max_norm),
                             frame_max_abs_component=summary(self.max_component))
        return out


def processed_digest(path):
    if path is None:
        return sourced(None)
    if not path.is_dir():
        return sourced(_sha256(path), "processed")
    digest = hashlib.sha256()
    members = sorted(path.rglob("*"), key=lambda p: p.relative_to(path).as_posix())
    for member in members:
        if member.is_symlink() or not (member.is_file() or member.is_dir()):
            raise ValueError(f"processed directory contains a non-regular entry: {member}")
        if member.is_file():
            name = member.relative_to(path).as_posix().encode("utf-8")
            digest.update(len(name).to_bytes(8, "big") + name)
            digest.update(bytes.fromhex(_sha256(member)))
    return sourced(digest.hexdigest(), "processed_tree")


def build_card(path, meta=None, processed=None, audit=None, pair_limit=PAIR_LIMIT):
    if pair_limit < 0:
        raise ValueError("pair limit must be nonnegative")
    original = _sha256(path)
    notes = metadata(meta)
    audit_digest = None
    if audit:
        payload = audit.read_bytes()
        report = json.loads(payload)
        if not isinstance(report, dict):
            raise ValueError("audit must be a JSON object")
        entries = report.get("files")
        if not isinstance(entries, list) or not any(
                isinstance(f, dict) and f.get("sha256") == original for f in entries):
            raise ValueError("audit does not cover this original SHA-256")
        audit_digest = hashlib.sha256(payload).hexdigest()

    compositions, sizes, patterns = Counter(), Counter(), Counter()
    volumes, determinants = [], []
    lattice_without_pbc = 0
    labels, duplicates, grouping = Labels(), DuplicateCounts(), Grouping()
    with path.open(encoding="utf-8") as stream:
        for index, (n, comment, rows) in enumerate(raw_frames(stream)):
            try:
                header = header_fields(comment)
                arrays = columns(header.get("Properties", "species:S:1:pos:R:3"), rows)
                species, xyz = geometry(arrays, n)
                composition = tuple(sorted(Counter(species).items()))
                cell, pbc = cell_and_pbc(header)
                volume = None
                if cell is not None:
                    lattice_without_pbc += pbc is None
                    det = float(np.linalg.det(cell))
                    determinants.append(det)
                    volume = abs(det)
                    volumes.append(volume)
                labels.add(header, arrays, n)
                duplicates.add(index, species, xyz, cell, pbc)
                grouping.add(header, (composition, pbc, cell is not None), volume)
            except ValueError as exc:
                raise ValueError(f"frame {index}: {exc}") from exc
            compositions[composition] += 1
            sizes[n] += 1
            patterns[pbc] += 1
    frames = sum(sizes.values())
    if not frames:
        raise ValueError("empty dataset")
    merged = MergedFamilies(grouping.ids, len(grouping.groups))
    duplicate_report = duplicates.report(pair_limit, merged)
    return {
        "schema_version": 1,
        "provenance": {k: sourced(notes.get(k), "meta", "missing_meta") for k in META_FIELDS},
        "original_sha256": sourced(original),
        "processed_sha256": processed_digest(processed),
        "audit_sha256": sourced(audit_digest, "audit"),
        "elements": sorted({symbol for comp in compositions for symbol, count in comp}),
        "compositions": [{"counts": dict(c), "frames": count} for c, count in sorted(compositions.items())],
        "structure_count": frames, "atom_count": sum(n*count for n, count in sizes.items()),
        "atom_count_distribution": dict(sizes),
        "cell": {"frames": len(volumes), "lattice_without_pbc_frames": lattice_without_pbc, "volume": summary(volumes), "determinant": summary(determinants)},
        "pbc_distribution": [{"pattern": sourced(p), "frames": count, "fraction": count/frames}
                             for p, count in sorted(patterns.items(), key=lambda item: item[0] or "")],
        "labels": labels.report(), "duplicates": duplicate_report, "grouping": grouping.report(merged),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    for flag in ("json", "md", "meta", "processed", "audit"):
        parser.add_argument("--"+flag, type=Path, required=flag == "json")
    parser.add_argument("--pair-limit", type=int, default=PAIR_LIMIT,
                        help="maximum triples per pair list (default %(default)s), with complete counts")
    args = parser.parse_args(argv)
    try:
        inputs = [p for p in (args.path, args.meta, args.processed, args.audit) if p]
        for output in (p for p in (args.json, args.md) if p):
            if args.processed and args.processed.resolve() in output.resolve().parents:
                raise ValueError("card output must be outside the hashed processed directory")
            if any(output.resolve() == p.resolve() or
                   (output.exists() and p.exists() and output.samefile(p)) for p in inputs):
                raise ValueError("card output paths must be distinct from inputs and each other")
            inputs.append(output)
        card = build_card(args.path, args.meta, args.processed, args.audit, args.pair_limit)
        data = json.dumps(card, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        args.json.write_bytes(data.encode("utf-8"))
        if args.md:
            args.md.write_bytes(("# Dataset registry card\n\n```json\n" + data + "```\n").encode("utf-8"))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
