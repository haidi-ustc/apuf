"""Audit stored extxyz labels and their interpretation by ASE before splitting.

Run python tools/audit_labels.py FILE_OR_SPLIT_DIRECTORY --json report.json.
Conversion fields describe the source. A null value means unresolved. The
six-vector shear factor is stored shear divided by the matrix shear, so divide
the three stored Voigt shears by this factor when unpacking them.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from io import StringIO
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import _parse_properties
from src.stress_convention import classify, label_gate, stress_volume_consistency


VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
INDICES = {name: tuple("xyz".index(axis) for axis in name) for name in VOIGT}
GPA = 160.21766208
ENERGY_UNITS = {"ev": ("eV", 1.), "mev": ("meV", 0.001), "ha": ("Hartree", 27.211386245988),
                "hartree": ("Hartree", 27.211386245988)}
FORCE_UNITS = {"ev/a": ("eV/A", 1.), "mev/a": ("meV/A", .001),
               "ha/bohr": ("Hartree/Bohr", 51.4220674763),
               "hartree/bohr": ("Hartree/Bohr", 51.4220674763)}
STRESS_UNITS = {"ev/a3": ("eV/A^3", 1.), "gpa": ("GPa", 1 / GPA),
                "kbar": ("kBar", 1 / (10 * GPA))}
NORMALIZATIONS = {"total": "total", "per_structure": "total", "per_atom": "per_atom"}
SIGNS = {"tensile_positive": "tensile_positive", "compressive_positive": "compressive_positive"}
ENERGY_KEYS = ("energy", "energy_per_atom", "total_energy", "free_energy", "REF_energy")
FORCE_KEYS = ("forces", "force", "REF_forces")
SIX_KEYS = ("stress_voigt", "stress6", "stress_6", "voigt_stress")
STRESS_KEYS = ("stress", "stress_tensor", "stress9", "stress_9", "REF_stress", *SIX_KEYS, "virial")
# Identity binds the empirical Li sanity range to the packaged example and
# the dataset/split entries in reports/v072_provenance.json.
LI_DIGESTS = {
    "39dac301c781a48b42f6ab8a9418a16a31af9f18187021ea8bd81042bbb3a79c",
    "26b790601a03dc28a8ff6c334ee0546746519714dbaa11c0b85d15c08ecb1f12",
    "47290ef2edb891b032b663f90505602b87a5304a391d49f6bb2e0b2cd81edbf3",
    "dfbcf83510d7f3a7b27e6f97328bee84d19d1135268190f737b0575f666e2b4f",
    "79a3261fc3151f210e106bb498b0225b12c1e82a91e34fbd571008afbadeb832",
}
LI_RANGE = (-1.9065, -.2405)  # includes the rounding interval in the published range
HEADER_ITEM = re.compile(r'''(?P<key>[^\s=]+)\s*=\s*(?P<value>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\{[^}]*\}|\[[^\]]*\]|[^\s]+)''')


def header_fields(header):
    """Keep scalar text and original tensor order, including six-value stress=."""
    meta = {}
    for token in HEADER_ITEM.finditer(header):
        key, value = token.group("key", "value")
        if key in meta:
            raise ValueError(f"duplicate header key {key}")
        if value[0] in "\"'{[":
            value = value[1:-1]
        meta[key] = value
    return meta


def stats(values):
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    out = {"count": int(values.size), "nan": int(np.isnan(values).sum()),
           "inf": int(np.isinf(values).sum())}
    if finite.size:
        out.update(min=float(finite.min()), max=float(finite.max()), mean=float(finite.mean()),
                   median=float(np.median(finite)), std=float(finite.std()))
    return out


def same(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        return False
    if left.dtype.kind in "USO" or right.dtype.kind in "USO":
        return bool(np.array_equal(left.astype(str), right.astype(str)))
    if left.dtype.kind in "iub" and right.dtype.kind in "iub":
        return bool(np.array_equal(left, right))
    return bool(np.allclose(left, right, rtol=1e-8, atol=1e-10))


def unit_name(value):
    return (value.lower().replace("ångström", "a").replace("angstrom", "a")
            .replace("å", "a").replace("³", "3").replace("^", "").replace(" ", ""))


def declaration(meta, keys, choices, issues, normalize=str.lower):
    found = {key: meta[key] for key in keys if key in meta}
    if not found:
        return None
    values = [choices.get(normalize(raw)) for raw in found.values()]
    if None in values or len(set(values)) != 1:
        issues.append(f"Unsupported or conflicting declarations {found}")
        return None
    return values[0]


def first_key(source, choices):
    return next((k for k in choices if k in source), None)


def raw_frames(stream):
    index = 0
    for line in stream:
        if not line.strip():
            continue
        n = int(line)
        if n <= 0:
            raise ValueError(f"frame {index} declares {n} atoms")
        header = stream.readline()
        rows = list(itertools.islice(stream, n))
        if not header or len(rows) != n:
            raise ValueError(f"truncated frame {index}: {len(rows)} of {n} declared atom rows")
        yield n, header, rows
        index += 1


def columns(spec, rows):
    props = _parse_properties(spec)
    width = sum(w for _, _, w in props)
    tokens = [line.split() for line in rows]
    if any(len(row) != width for row in tokens):
        raise ValueError("atom row width differs from Properties")
    out = {}
    start = 0
    for name, kind, w in props:
        if name in out:
            raise ValueError(f"duplicate atom property {name}")
        dtype = {"R": float, "I": int}.get(kind, str)
        array = np.array([row[start:start+w] for row in tokens], dtype=dtype)
        out[name] = array[:, 0] if w == 1 else array
        start += w
    return out


def ase_array(atoms, key):
    if atoms is None:
        return None
    arrays = atoms.arrays
    if key in arrays:
        return arrays[key]
    if key in atoms.info:
        return atoms.info[key]
    results = atoms.calc.results if atoms.calc is not None else {}
    return results.get(key)


def force_report(raw, atoms, key, issues):
    report = {"key": key, "upstream_atom_assignment": "not verifiable from the file"}
    if key is None:
        issues.append("Missing force label")
        return report
    values = np.asarray(raw[key], dtype=float)
    report.update(shape=list(values.shape), components=stats(values))
    if values.shape != (len(values), 3) or not np.isfinite(values).all():
        issues.append("Invalid force shape or non-finite force components")
        return report
    report["magnitudes"] = stats(np.linalg.norm(values, axis=1))
    loaded = ase_array(atoms, key)
    report["ase_forces_match_rows"] = loaded is not None and same(values, loaded)
    if not report["ase_forces_match_rows"]:
        issues.append("ASE force array differs from the stored rows or is unavailable")
    identity_keys = [k for k in ("id", "ids", "atom_id", "atom_ids", "index", "indices", "tags", "magmoms") if k in raw]
    excluded = {*FORCE_KEYS, "force_id", "force_ids", "species", "element", "Z", "numbers", "pos", "positions"}
    identity_keys.extend(k for k in raw if k not in excluded and k not in identity_keys)
    id_key = next((k for k in identity_keys if len(np.unique(raw[k], axis=0)) == len(values)),
                  next(iter(identity_keys), None))
    report["identity_property"] = id_key
    if id_key is None:
        issues.append("Atom ordering not verifiable from the file: no stored per-atom identity property")
        return report
    ids = np.asarray(raw[id_key])
    report["distinct_identity_rows"] = int(len(np.unique(ids, axis=0)))
    reader_ids = ase_array(atoms, id_key)
    report["ase_identity_matches_rows"] = reader_ids is not None and same(ids, reader_ids)
    if not report["ase_identity_matches_rows"] or report["distinct_identity_rows"] != len(values):
        issues.append(f"Atom ordering not verifiable from the file: {id_key} unavailable, non-unique or reordered")
        return report
    force_ids = first_key(raw, ("force_id", "force_ids"))
    if force_ids is not None and id_key in ("id", "ids", "atom_id", "atom_ids", "index", "indices"):
        force_reader_ids = ase_array(atoms, force_ids)
        if not same(raw[force_ids], ids) or force_reader_ids is None or not same(raw[force_ids], force_reader_ids):
            issues.append(f"Independent {force_ids} disagrees with {id_key} or ASE readback")
            return report
        report["upstream_atom_assignment"] = f"stored {force_ids} agrees row-by-row with unique {id_key}"
    else:
        issues.append("Upstream force assignment not verifiable from the file: independent atom/force IDs unavailable")
    if report["ase_forces_match_rows"]:
        report["atom_order"] = "stored_atom_rows"
    return report


def axis_orders(meta, issues):
    six, nine = [], []
    for key in ("stress_voigt_order", "voigt_order", "stress_order", "stress_tensor_order"):
        if key not in meta:
            continue
        order = re.split(r"[\s,]+", meta[key].lower().strip())
        if key != "stress_tensor_order" and sorted(order) == sorted(VOIGT):
            six.append(order)
        elif key in ("stress_tensor_order", "stress_order") and set(order) == {a+b for a in "xyz" for b in "xyz"} and len(order) == 9:
            nine.append(order)
        else:
            issues.append(f"Invalid {key}={meta[key]}")
    for orders in (six, nine):
        if orders and not unanimous(orders):
            issues.append("Conflicting declared stress order aliases")
    return unanimous(six), unanimous(nine)


def unpack_six(vector, order, factor):
    matrix = np.zeros((3, 3))
    for label, value in zip(order, vector):
        i, j = INDICES[label]
        matrix[i, j] = matrix[j, i] = value if i == j else value / factor
    return matrix


def stress_report(meta, atoms, key, issues):
    order, tensor_order = axis_orders(meta, issues)
    declared_factor = declaration(meta, ("stress_shear_factor", "voigt_shear_factor"),
                                  {"1": 1, "1.0": 1, "2": 2, "2.0": 2}, issues)
    result = {"key": key, "declared_voigt_order": order, "declared_shear_factor": declared_factor,
              "declared_tensor_order": tensor_order, "ase_voigt_order": list(VOIGT),
              "order": None, "shear_factor": None}
    if key is None:
        issues.append("Missing stress label")
        return result, None
    values = np.asarray(meta[key].split(), dtype=float)
    result["stored_components"] = stats(values)
    result["stored_count"] = len(values)
    if not np.isfinite(values).all() or len(values) not in (6, 9):
        issues.append("Stress requires six or nine finite components")
        return result, None
    if len(values) == 6:
        if order is None:
            issues.append("Six-component stress lacks a declared Voigt order")
            return result, None
        result.update(order=order, shear_factor=declared_factor,
                      shear_evidence="source declaration only; no independent stored matrix")
        if declared_factor is None:
            issues.append("Six-component stress lacks evidence for its shear factor")
        # The trace is independent of shear scaling.
        matrix = unpack_six(values, order, declared_factor or 1)
        result["symmetry"] = "by construction when unpacked; no independent lower triangle"
        reader_key = "audit_source_stress" if key == "stress" else key
        loaded = ase_array(atoms, reader_key)
        result["ase_stored_vector_matches"] = loaded is not None and same(values, loaded)
        if not result["ase_stored_vector_matches"]:
            issues.append("Stored six-vector unavailable or differs in ASE readback")
        if key == "stress":
            result["ase_comparison"] = "ASE reserves stress= for nine values; read geometry with key renamed"
            issues.append("Reserved six-value stress= cannot be verified through ASE get_stress")
        return result, matrix

    matrix = values.reshape((3, 3), order="F")
    if tensor_order:
        declared = np.empty((3, 3))
        for label, value in zip(tensor_order, values):
            declared["xyz".index(label[0]), "xyz".index(label[1])] = value
        result["declared_tensor_matches_extxyz"] = same(declared, matrix)
        if not result["declared_tensor_matches_extxyz"]:
            issues.append("Declared nine-component tensor order conflicts with ASE extxyz 3x3 packing")
    result["max_asymmetry"] = float(np.abs(matrix - matrix.T).max())
    result["symmetric"] = same(matrix, matrix.T)
    if not result["symmetric"]:
        issues.append("Stored nine-component stress is asymmetric before ASE reduction")
    result["order"] = (tensor_order if result.get("declared_tensor_matches_extxyz")
                       else None if tensor_order else "extxyz_3x3_fortran")
    result["tensor_order_evidence"] = ("source header compared with extxyz layout" if tensor_order
                                       else "implicit extxyz 3x3 Fortran layout")
    packed = np.array([matrix[INDICES[axis]] for axis in VOIGT])
    if key == "stress":
        try:
            ase_stress = atoms.get_stress(voigt=True, apply_constraint=False) if atoms is not None else None
        except (RuntimeError, ValueError, KeyError):
            ase_stress = None
        result["ase_voigt_matches_stored_tensor"] = ase_stress is not None and same(packed, ase_stress)
        if not result["ase_voigt_matches_stored_tensor"]:
            issues.append("ASE six-component stress differs from the raw matrix in xx yy zz yz xz xy order")
    else:
        loaded = ase_array(atoms, key)
        result["ase_stored_tensor_matches"] = (loaded is not None and
            (same(values, loaded) or same(matrix, loaded)))
        if not result["ase_stored_tensor_matches"]:
            issues.append(f"Stored {key} matrix unavailable or differs in ASE readback")
    result["stored_shear_counts"] = {"full_matrix_per_symmetric_pair": 2, "six_vector_per_pair": 1}
    if key == "virial":
        six_key = first_key(meta, ("virial_voigt",))
    else:
        six_key = next((name for name in (*SIX_KEYS, "stress") if name != key and name in meta
                        and (name in SIX_KEYS or len(meta[name].split()) == 6)), None)
    if six_key is None:
        result.update(shear_factor=declared_factor,
                      shear_evidence="raw matrix and ASE packing share one source; no independent stored six-vector")
        if declared_factor is None:
            issues.append("Physical shear scale lacks an independent six-vector or source declaration")
        return result, matrix
    observed = np.asarray(meta[six_key].split(), dtype=float)
    result["six_key"] = six_key
    result["six_components"] = stats(observed)
    if len(observed) != 6 or not np.isfinite(observed).all():
        issues.append(f"Invalid independently stored {six_key} vector")
        return result, matrix
    reader_key = "audit_source_stress" if six_key == "stress" else six_key
    loaded_six = ase_array(atoms, reader_key)
    result["ase_auxiliary_six_matches"] = loaded_six is not None and same(observed, loaded_six)
    if not result["ase_auxiliary_six_matches"]:
        issues.append("Independent six-vector disagrees with ASE readback")
    if six_key == "stress":
        issues.append("Reserved six-value stress= cannot be verified through ASE get_stress")
    candidate_order = order or list(VOIGT)
    expected = np.array([matrix[INDICES[name]] for name in candidate_order])
    shear = np.array([name[0] != name[1] for name in candidate_order])
    matches = []
    errors = {}
    for factor in (1, 2):
        candidate = expected.copy()
        candidate[shear] *= factor
        errors[str(factor)] = float(np.max(np.abs(candidate - observed)))
        if same(observed, candidate):
            matches.append(factor)
    result["six_vs_matrix_max_abs_error_by_shear_factor"] = errors
    result["six_order_tested"] = candidate_order
    if not matches or (declared_factor is not None and declared_factor not in matches):
        issues.append("Independent six-vector conflicts with tensor, declared order or shear factor")
    elif len(matches) == 1 or declared_factor is not None:
        result["shear_factor"] = declared_factor or matches[0]
        if order is None:
            # Equal components make permutation tests observationally indistinguishable.
            candidate = expected.copy()
            candidate[shear] *= result["shear_factor"]
            unique = all(not np.isclose(x, y, rtol=1e-8, atol=1e-10)
                         for x, y in itertools.combinations(candidate, 2))
            if not unique:
                issues.append("Independent six-vector cannot distinguish all axis permutations")
            else:
                result["verified_six_order"] = candidate_order
        else:
            result["verified_six_order"] = order
    else:
        issues.append("Independent six-vector does not distinguish shear factor one from two")
    return result, matrix


def inspect_frame(index, n, header, rows, known_li=False):
    meta = header_fields(header)
    raw = columns(meta.get("Properties", "species:S:1:pos:R:3"), rows)
    issues = []
    energy_key = first_key(meta, ENERGY_KEYS)
    force_key = first_key(raw, FORCE_KEYS)
    stress_key = first_key(meta, STRESS_KEYS)
    if stress_key is not None and len(meta[stress_key].split()) == 6:
        stress_key = next((k for k in STRESS_KEYS if k in meta and k != "virial" and
                           len(meta[k].split()) == 9), stress_key)
    # ASE requires nine values for the reserved stress field. Read the actual
    # raw six-vector separately while keeping ASE's atom and cell cross-check.
    reader_header = header
    if "stress" in meta and len(meta["stress"].split()) == 6:
        reader_header = HEADER_ITEM.sub(lambda m: m.group().replace("stress", "audit_source_stress", 1)
                                        if m.group("key") == "stress" else m.group(), header)
    try:
        atoms = read(StringIO(f"{n}\n{reader_header}" + "".join(rows)), format="extxyz", index=0)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        issues.append(f"ASE readback failed: {exc}")
        atoms = None

    lattice = np.asarray(meta.get("Lattice", "").split(), dtype=float)
    det = None
    if len(lattice) == 9 and np.isfinite(lattice).all():
        cell = lattice.reshape(3, 3)
        det = float(np.linalg.det(cell))
        if atoms is None or not same(cell, atoms.cell.array):
            issues.append("Raw lattice row vectors disagree with ASE or ASE unavailable")
    if det is None or not math.isfinite(det) or det == 0:
        issues.append("Cell has missing, non-finite or zero volume")
    flags = meta.get("pbc", "T T T" if lattice.size == 9 else "F F F").lower().split()
    logical = {"t": True, "true": True, "1": True, "f": False, "false": False, "0": False}
    pbc = [logical[v] for v in flags] if len(flags) == 3 and all(v in logical for v in flags) else None
    if atoms is None or pbc != atoms.pbc.tolist():
        issues.append("PBC flags unavailable or different in ASE readback")
    if pbc != [True, True, True]:
        issues.append("Three-dimensional periodic hydrostatic check requires pbc=T T T")
    species_key = first_key(raw, ("species", "element", "Z", "numbers"))
    if species_key is None:
        raise ValueError(f"frame {index} lacks species or atomic numbers")
    species = [str(x) for x in raw[species_key]]
    pos_key = first_key(raw, ("pos", "positions"))
    if (pos_key is None or atoms is None or not np.isfinite(np.asarray(raw[pos_key], dtype=float)).all()
            or not same(raw[pos_key], atoms.positions)):
        issues.append("Stored positions missing, non-finite or different from ASE positions")
    if atoms is not None:
        read_species = (atoms.numbers.astype(str).tolist() if species_key in ("Z", "numbers")
                        else atoms.get_chemical_symbols())
        if species != read_species or len(atoms) != n:
            issues.append("Stored species or atom count differs from ASE readback")

    energy_unit = declaration(meta, ("energy_unit", "energy_units"), ENERGY_UNITS, issues, unit_name)
    force_unit = declaration(meta, ("force_unit", "force_units", "forces_unit", "forces_units"),
                             FORCE_UNITS, issues, unit_name)
    if stress_key == "virial":
        stress_unit = declaration(meta, ("virial_unit", "virial_units", "stress_unit", "stress_units"),
                                  {"ev": ("eV", 1.)}, issues, unit_name)
    else:
        stress_unit = declaration(meta, ("stress_unit", "stress_units"), STRESS_UNITS, issues, unit_name)
    normalization = declaration(meta, ("energy_normalization",), NORMALIZATIONS, issues)
    key_normalization = {"energy_per_atom": "per_atom", "total_energy": "total"}.get(energy_key)
    if key_normalization and normalization and normalization != key_normalization:
        issues.append("Energy key conflicts with energy_normalization")
        normalization = None
    elif normalization is None:
        normalization = key_normalization
    sign = declaration(meta, ("stress_sign",), SIGNS, issues)
    length_keys = ("length_unit", "length_units", "position_unit", "position_units", "cell_unit", "cell_units")
    length = declaration(meta, length_keys,
                         {"a": "A"}, issues, unit_name)
    if not any(key in meta for key in length_keys):
        length = "A"  # ASE extxyz geometry convention
    if not length:
        issues.append("Uncalibrated cell length conflicts with extxyz angstrom geometry")
    energy = float(meta[energy_key]) if energy_key else None
    basis = "explicit key or energy_normalization header" if normalization else None
    bounds = None
    range_source = None
    if "energy_per_atom_range_eV" in meta:
        limits = np.array(re.split(r"[\s,]+", meta["energy_per_atom_range_eV"].strip()), dtype=float)
        if limits.size == 2 and np.isfinite(limits).all() and limits[0] <= limits[1]:
            bounds = limits.tolist()
            range_source = "energy_per_atom_range_eV header"
        else:
            issues.append("Invalid declared energy_per_atom_range_eV interval")
    elif known_li and set(species) == {"Li"}:
        bounds = list(LI_RANGE)
        range_source = "SHA-256-identified Li family, docs/CAPACITY_V066.md including reference rounding"
    sanity = {"range_eV_per_atom": bounds, "source": range_source,
              "basis": "declared energy unit" if energy_unit else "conditional eV hypothesis"}
    if bounds is not None and energy is not None:
        lo, hi = bounds
        scale = energy_unit[1] if energy_unit else 1.
        total_ok = lo <= energy * scale / n <= hi
        per_atom_ok = lo <= energy * scale <= hi
        sanity.update(raw_as_total_in_range=total_ok, raw_as_per_atom_in_range=per_atom_ok)
        if normalization is not None and not (total_ok if normalization == "total" else per_atom_ok):
            issues.append("Energy normalization disagrees with applicable per-atom sanity interval")
            normalization = None
            basis = "conflicting key/declaration and magnitude evidence"
        elif (energy_key == "energy" and total_ok and not per_atom_ok and normalization is None
              and "energy_normalization" not in meta):
            normalization = "total"
            basis = "ASE total-energy key plus magnitude check against " + range_source
    else:
        sanity["finding"] = "unresolved magnitude evidence: no applicable interval or no energy"
    if energy is None or not math.isfinite(energy):
        issues.append("Missing or non-finite energy")
    if energy_unit is None:
        issues.append("Absolute energy unit lacks source declaration")
    if normalization is None:
        issues.append("Total versus per-atom normalization lacks source declaration or explicit key")
    if force_unit is None:
        issues.append("Force unit lacks source declaration")
    forces = force_report(raw, atoms, force_key, issues)
    stress, matrix = stress_report(meta, atoms, stress_key, issues)
    if matrix is not None:
        hydrostatic = float(np.trace(matrix) / 3)
        stress["hydrostatic_raw"] = hydrostatic
        stress["trace_raw"] = float(np.trace(matrix))
        stress["offdiagonal_components"] = stats([matrix[INDICES[axis]] for axis in VOIGT[3:]])
    composition = dict(sorted(Counter(species).items()))
    energy_result = {"key": energy_key, "raw": energy, "raw_divided_by_n": None if energy is None else energy/n,
                     "nan": energy is not None and math.isnan(energy),
                     "inf": energy is not None and math.isinf(energy),
                     "unit": energy_unit[0] if energy_unit else None, "normalization": normalization,
                     "normalization_evidence": basis, "sanity": sanity}
    if energy_unit and normalization and energy is not None:
        total_eV = energy * energy_unit[1] * (n if normalization == "per_atom" else 1)
        energy_result.update(total_eV=total_eV, per_atom_eV=total_eV/n)
    forces["unit"] = force_unit[0] if force_unit else None
    stress.update(declared_unit=stress_unit[0] if stress_unit else None, declared_sign=sign)
    geometries = {"determinant": det, "volume": abs(det) if det is not None else None,
                  "handedness": None if det is None else ("right" if det > 0 else "left" if det < 0 else "singular"),
                  "pbc": pbc, "pbc_header": meta.get("pbc"), "length_unit": length}
    declarations = {k: v for k, v in meta.items() if "unit" in k or k in
                    ("stress_sign", "stress_shear_factor", "voigt_shear_factor", "stress_order",
                     "stress_voigt_order", "stress_tensor_order", "voigt_order", "energy_normalization",
                     "energy_per_atom_range_eV")}
    record = {"index": index, "atom_count": n, "composition": composition, "cell": geometries,
              "header_declarations": declarations, "energy": energy_result, "forces": forces, "stress": stress,
              "has_energy": energy_key is not None, "has_forces": force_key is not None,
              "has_stress": stress_key is not None, "issues": issues}
    regression = None
    if (energy is not None and math.isfinite(energy) and matrix is not None and np.isfinite(matrix).all()
            and det is not None and math.isfinite(det) and det != 0 and pbc == [True, True, True]):
        scale = energy_unit[1] if energy_unit else 1.
        regression = {"composition": composition, "energy": energy * scale * (n if normalization == "per_atom" else 1),
                      "stress": matrix.ravel().tolist(), "lattice": lattice.tolist()}
    return record, regression


def convention_parts(convention):
    if convention == "unrecognized":
        return None, None
    sign = "compressive_positive" if convention.startswith("compressive") else "tensile_positive"
    unit = {"GPa": "GPa", "kBar": "kBar"}.get(convention.rsplit("_", 1)[-1], "eV/A^3")
    return unit, sign


def group_report(composition, records, samples):
    reasons = []
    report = {"composition": dict(composition), "frames": len(records), "frames_used": len(samples),
              "slope_trace_over_dEdV": None, "correlation": None, "convention": None,
              "status": "unresolved", "issues": reasons, "unit": None, "sign": None}
    calibrated = all(f["energy"]["unit"] and f["energy"]["normalization"] for f in records)
    report["energy_basis"] = ("declared energy units converted to total eV" if calibrated else
                              "conditional: undeclared energy unit treated as eV and undeclared normalization as total")
    report["volume_basis"] = "abs(det(row-vector extxyz lattice)), length in angstrom"
    if any(f["cell"]["length_unit"] is None for f in records):
        reasons.append("Absolute stress unit is conditional on unsupported or conflicting length units")
        report["volume_basis"] += " (conditional; source length declarations conflict or are unsupported)"
    if not calibrated:
        reasons.append("Absolute stress scale is conditional on unknown energy unit or normalization")
    if any(f["stress"]["declared_unit"] is None and
           {"stress_unit", "stress_units", "virial_unit", "virial_units"}.intersection(f["header_declarations"])
           for f in records):
        reasons.append("Stress unit declaration is unsupported or contradictory")
    if any("stress_sign" in f["header_declarations"] and f["stress"]["declared_sign"] is None for f in records):
        reasons.append("Stress sign declaration is unsupported")
    if len(records) != len(samples):
        reasons.append("Some group frames lack usable energy, tensor, PBC or volume")
    # A virial in energy units acquires pressure dimensions only after division
    # by each frame's own volume. A single typical volume can hide a mismatch.
    divided = []
    for frame in samples:
        volume = abs(float(np.linalg.det(np.asarray(frame["lattice"]).reshape(3, 3))))
        divided.append(dict(frame, stress=[s / volume for s in frame["stress"]]))
    try:
        virial = stress_volume_consistency(divided)
        k = virial["slope_trace_over_dEdV"]
        report["virial_hypothesis"] = {
            "test": "tr(stored tensor)/(3 V) vs dE/dV; candidate energy unit eV",
            "slope": k, "correlation": virial["correlation"],
            "compatible": (classify(k) in ("apuf_ase_tensile_positive_eV_A3", "compressive_positive_eV_A3")
                           and label_gate(virial) != "INCONCLUSIVE" and virial["correlation"] * k > 0),
        }
    except (ValueError, ArithmeticError) as exc:
        report["virial_hypothesis"] = {"compatible": None, "reason": str(exc)}
    try:
        fit = stress_volume_consistency(samples)
    except (ValueError, ArithmeticError) as exc:
        reasons.append(f"Hydrostatic E(V) regression inconclusive: {exc}")
        return report
    report.update(fit)
    convention = classify(fit["slope_trace_over_dEdV"])
    gate = label_gate(fit)
    report.update(convention=convention, label_gate=gate)
    virial_keys = [f["stress"]["key"] == "virial" for f in records]
    if all(virial_keys):
        hypothesis = report["virial_hypothesis"]
        if not hypothesis["compatible"]:
            reasons.append("Volume-normalized virial does not establish an eV scale and sign")
            return report
        unit = "eV"
        sign = "tensile_positive" if hypothesis["slope"] > 0 else "compressive_positive"
        report["convention"] = sign + "_virial_eV"
    else:
        if any(virial_keys):
            reasons.append("Group mixes stress and virial keys")
        if report["virial_hypothesis"]["compatible"] and not all(f["stress"]["declared_unit"] for f in records):
            reasons.append("Volume-normalized virial hypothesis also fits; independent source stress units required")
        if gate == "INCONCLUSIVE" or fit["correlation"] * fit["slope_trace_over_dEdV"] <= 0:
            reasons.append("Weak, inconsistent or unrecognized hydrostatic sign/unit evidence")
            return report
        unit, sign = convention_parts(convention)
    for field, measured in (("unit", unit), ("sign", sign)):
        declared = {f["stress"]["declared_" + field] for f in records} - {None}
        if declared - {measured}:
            reasons.append(f"Declared stress {field} {sorted(declared)} conflicts with hydrostatic fit {measured}")
    if not reasons:
        report.update(status="resolved", unit=unit, sign=sign)
    return report


def unanimous(values):
    if not values or values[0] is None or any(value != values[0] for value in values):
        return None
    return values[0]


def file_summary(result, regressions):
    records = result["frames"]
    buckets = defaultdict(list)
    for frame, regression in zip(records, regressions):
        buckets[tuple(frame["composition"].items())].append((frame, regression))
    for composition, rows in buckets.items():
        result["groups"].append(group_report(composition, [row[0] for row in rows],
                                              [row[1] for row in rows if row[1] is not None]))
    issues = result["issues"]
    energies = [f["energy"]["raw"] for f in records if f["energy"]["raw"] is not None]
    per_atom = [f["energy"]["raw_divided_by_n"] for f in records if f["energy"]["raw"] is not None]
    summary = {"complete_frames": len(records), "label_counts": {k: sum(f["has_" + k] for f in records)
               for k in ("energy", "forces", "stress")}, "raw_energy": stats(energies),
               "raw_energy_divided_by_n": stats(per_atom),
               "total_energy_eV": stats([f["energy"]["total_eV"] for f in records if "total_eV" in f["energy"]]),
               "per_atom_energy_eV": stats([f["energy"]["per_atom_eV"] for f in records if "per_atom_eV" in f["energy"]])}
    if records and all(set(f["composition"]) == {"Li"} for f in records):
        summary["Li_sanity_reference"] = {
            "energy_per_atom_eV_range": [-1.906, -0.241], "source": "docs/CAPACITY_V066.md, Li split",
            "rounding_tolerance_eV": .0005, "source_family_digest_match": result["sha256"] in LI_DIGESTS,
            "raw_divided_by_n_in_range": sum(LI_RANGE[0] <= x <= LI_RANGE[1] for x in per_atom),
            "raw_in_range": sum(LI_RANGE[0] <= x <= LI_RANGE[1] for x in energies),
            "scope": "comparison under eV hypothesis; range and spread alone cannot calibrate units or normalization"}
    result["summary"] = summary
    groups = result["groups"]
    for group in groups:
        for reason in group["issues"]:
            issues.append(f"{group['composition']}: {reason}")
    for reason, count in Counter(reason for frame in records for reason in dict.fromkeys(frame["issues"])).items():
        issues.append(f"{count} frame(s): {reason}")

    conversion = result["conversion"]
    for section, fields in (("energy", ("key", "unit", "normalization")), ("forces", ("key", "unit", "atom_order")),
                            ("stress", ("key", "order", "shear_factor"))):
        conversion[section] = {}
        for field in fields:
            value = unanimous([f[section].get(field) for f in records])
            conversion[section][field] = value
            if value is None:
                issues.append(f"No file-wide {section}.{field} established")
    stress = conversion["stress"]
    stress.update(unit=unanimous([g["unit"] for g in groups]), sign=unanimous([g["sign"] for g in groups]),
                  voigt_order=unanimous([f["stress"].get("verified_six_order") or f["stress"]["declared_voigt_order"]
                                         for f in records]))
    if not stress["voigt_order"] and any(f["stress"].get("six_key") or f["stress"].get("stored_count") == 6
                                         for f in records):
        issues.append("No common verified source Voigt order across frames using six-component vectors")
    if stress["unit"] is None or stress["sign"] is None:
        issues.append("No common calibrated stress sign and unit across all composition groups")
    energy_factor = dict(ENERGY_UNITS.values()).get(conversion["energy"]["unit"])
    force_factor = dict(FORCE_UNITS.values()).get(conversion["forces"]["unit"])
    stress_factor = dict(STRESS_UNITS.values()).get(stress["unit"])
    conversion["energy"]["factor_to_eV"] = energy_factor
    conversion["forces"]["factor_to_eV_per_A"] = force_factor
    stress["factor_to_tensile_eV_per_A3"] = ((-1 if stress["sign"] == "compressive_positive" else 1) * stress_factor
                                            if stress_factor is not None and stress["sign"] else None)
    if stress["unit"] == "eV" and stress["key"] == "virial":
        stress["conversion_to_tensile_eV_per_A3"] = (
            "-virial / abs(det(cell_A))" if stress["sign"] == "compressive_positive"
            else "virial / abs(det(cell_A))")
    if result["status"] != "error":
        result["status"] = "unresolved" if issues else "resolved"


EVIDENCE = {
    "geometry": "raw lattice rows vs ASE cell, signed determinant and absolute volume, ASE PBC flags",
    "energy": "header key and declarations, observed raw E and E/N distributions; Li reference when applicable",
    "forces": "stored per-atom property width, raw magnitudes, identity and force arrays vs ASE; units from header",
    "stress": "raw symmetry before ASE packing, independently stored six-vector when available, source declarations",
    "hydrostatic": "src.stress_convention.stress_volume_consistency, classify, label_gate; each composition separately",
    "source_units": "ASE readback and plausible magnitudes alone cannot calibrate physical units",
}


def audit_file(path):
    path = Path(path)
    result = {"path": str(path.resolve()), "sha256": None, "status": "unresolved", "frames": [], "groups": [],
              "issues": [], "conversion": {}, "evidence": EVIDENCE}
    regressions = []
    try:
        # Audit exactly the bytes identified by the digest, including a bad tail.
        data = path.read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        with StringIO(data.decode("utf-8")) as handle:
            for index, (n, header, rows) in enumerate(raw_frames(handle)):
                record, sample = inspect_frame(index, n, header, rows, result["sha256"] in LI_DIGESTS)
                result["frames"].append(record)
                regressions.append(sample)
        if not result["frames"]:
            raise ValueError("no complete frames")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result["status"] = "error"
        result["issues"].append(f"File error after {len(result['frames'])} complete frames: {exc}")
    file_summary(result, regressions)
    return finite_json(result)


def sources(path):
    if not path.is_dir():
        return [path]
    # Suffixes here discover inputs; every convention is read from the data.
    names = {"train", "valid", "validation", "val", "test"}
    return sorted(p for p in path.iterdir() if p.is_file() and
                  (p.suffix.lower() in (".xyz", ".extxyz") or p.name in names))


def audit_sources(inputs):
    files = [audit_file(p) for p in inputs]
    statuses = {f["status"] for f in files}
    status = "error" if not files or "error" in statuses else "unresolved" if "unresolved" in statuses else "resolved"
    return {"status": status, "files": files, "issues": [] if files else ["No train/valid/test split files found"]}


def audit_path(path):
    try:
        return audit_sources(sources(Path(path)))
    except OSError as exc:
        return {"status": "error", "files": [], "issues": [str(exc)]}


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def markdown(report):
    lines = ["# Label convention audit", "", f"Overall status **{report['status']}**.", ""]
    for reason in report["issues"]:
        lines.append("- " + reason)
    for entry in report["files"]:
        lines.extend([f"## {Path(entry['path']).name}", "",
                      f"**{entry['status']}** · {len(entry['frames'])} complete frames · SHA-256 `{entry['sha256']}`", ""])
        for group in entry["groups"]:
            lines.append(f"- {group['composition']} · {group['status']} · n={group['frames_used']}, "
                         f"slope={group['slope_trace_over_dEdV']}, r={group['correlation']}, "
                         f"candidate {group['convention']}, source unit {group['unit'] or 'unresolved'}, "
                         f"sign {group['sign'] or 'unresolved'}. {group['energy_basis']}.")
        for reason in entry["issues"][:8]:
            lines.append("- " + reason)
        if len(entry["issues"]) > 8:
            lines.append(f"- The JSON report lists all {len(entry['issues'])} findings.")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", type=Path, required=True, metavar="OUT")
    args = parser.parse_args(argv)
    out, md = args.json, args.json.with_suffix(".md")
    try:
        try:
            inputs = sources(args.path)
            report = None
        except OSError as exc:
            inputs = []
            report = {"status": "error", "files": [], "issues": [str(exc)]}
        protected = [args.path, *inputs]
        for destination in (out, md):
            if any(destination.resolve() == p.resolve() or
                   (destination.exists() and p.exists() and destination.samefile(p)) for p in protected):
                raise ValueError("report destinations must be distinct from each other and the input files")
            protected.append(destination)
        if report is None:
            report = audit_sources(inputs)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        md.write_text(markdown(report), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Label audit file error: {exc}", file=sys.stderr)
        return 1
    print(f"{report['status']}: {out} and {md}")
    return {"resolved": 0, "unresolved": 2, "error": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
