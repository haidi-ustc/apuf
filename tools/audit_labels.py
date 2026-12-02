"""Audit stored extxyz labels and their interpretation by ASE before splitting.

Audit a file or split directory with --json OUT and an optional digest-bound
--declaration FILE. Use --frames-out PATH for the individual frame records.
Field verdicts distinguish measured and declared conversion factors.
The six-vector shear factor is stored shear divided by physical matrix shear.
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
from src.stress_convention import LABEL_GATE_MIN_ABS_CORRELATION, stress_volume_consistency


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


def layout_name(value):
    layout = str(value).strip().lower().replace("_", "-").replace("×", "x")
    if ("symmetric" in layout and "3x3" in layout) or any(t in layout for t in ("row-major", "column-major", "fortran")):
        return "symmetric_3x3"
    if "voigt" in layout or layout in ("six", "6"):
        return "voigt_6"
    return None


def canonical_fields(declared):
    """Translate source declarations while keeping the original wording in the report."""
    fields = {}
    for section, label, units in (("energy", "energy.unit", ENERGY_UNITS),
                                  ("force", "force.unit", FORCE_UNITS),
                                  ("stress", "stress.unit", {**STRESS_UNITS, "ev": ("eV", 1.)}),
                                  ("cell", "cell.unit", {"a": ("A", 1.)})):
        record = declared.get(section, {})
        if not isinstance(record, dict):
            raise ValueError(f"{section} declaration must be an object")
        if "unit" in record:
            unit = units.get(unit_name(str(record["unit"])))
            if unit is None:
                raise ValueError(f"unsupported {label}: {record['unit']!r}")
            fields[label] = unit[0]
    energy = declared.get("energy", {})
    stress = declared.get("stress", {})
    cell = declared.get("cell", {})
    for record, key, field, choices in (
        (energy, "normalization", "energy.normalization", NORMALIZATIONS),
        (stress, "sign", "stress.sign", SIGNS),
    ):
        if key in record:
            value = str(record[key]).strip().lower().replace("-", "_").replace(" ", "_")
            if value not in choices:
                raise ValueError(f"unsupported {field}: {record[key]!r}")
            fields[field] = choices[value]
    if "layout" in stress:
        layout = layout_name(stress["layout"])
        if layout is None:
            raise ValueError(f"unsupported stress.layout: {stress['layout']!r}")
        fields["stress.layout"] = layout
    force = declared.get("force", {})
    if "file atom order" in str(force.get("components", "")).lower():
        fields["force.atom_order"] = "stored_atom_rows"
    shear = stress.get("shear_factor", stress.get("shear"))
    if shear is not None:
        factors = {"1": 1, "1.0": 1, "tensor": 1, "tensor components": 1,
                   "tensor components (each off-diagonal counted as written, not doubled)": 1,
                   "2": 2, "2.0": 2, "doubled": 2, "engineering": 2, "engineering shear": 2}
        value = factors.get(str(shear).lower().strip())
        if value is None:
            raise ValueError(f"unsupported stress.shear: {shear!r}")
        fields["stress.shear_factor"] = value
    convention = cell.get("handedness", cell.get("convention"))
    if convention is not None:
        match = re.search(r"\b(right|left)\b", str(convention).lower().replace("_", "-"))
        if match:
            fields["cell.handedness"] = match.group(1)
        elif str(convention).strip().lower() not in ("row-vector", "row vector"):
            raise ValueError(f"unsupported cell convention: {convention!r}")
    return fields


def declaration_record(path, data, payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("declared"), dict):
        raise ValueError(f"{path}: expected a declared object")
    digest = str(payload.get("source_sha256", "")).lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError(f"{path}: expected a source_sha256 digest")
    ident = payload.get("declaration")
    if not isinstance(ident, str) or not ident.strip():
        raise ValueError(f"{path}: missing declaration id")
    return {"path": str(path.resolve()), "id": ident, "sha256": hashlib.sha256(data).hexdigest(),
            "source_sha256": digest, "declared": payload["declared"],
            "declared_fields": canonical_fields(payload["declared"]),
            "evidence": payload.get("evidence", []), "limits": payload.get("limits", [])}


def read_declaration(path):
    data = path.read_bytes()
    return declaration_record(path, data, json.loads(data))


def manifest_declaration(path, manifest, data):
    """Interpret the dataset writer's units and its explicitly named ASE convention."""
    units = manifest.get("units", {})
    if not isinstance(units, dict):
        raise ValueError(f"{path}: units must be an object")
    declared = {}
    for key, section in (("energy", "energy"), ("forces", "force"), ("positions", "cell")):
        if key in units:
            declared[section] = {"unit": units[key]}
    if "stress" in units:
        description = str(units["stress"])
        if description.startswith("ASE extxyz stress units; expected "):
            declared["stress"] = {"unit": description.split("expected ", 1)[1], "sign": "tensile-positive"}
        else:
            declared["stress"] = {"unit": description}
    record = declaration_record(path, data, {
        "declaration": "dataset_manifest.units", "declared": declared,
        "source_sha256": manifest.get("source_sha256"),
        "evidence": ["dataset_manifest.json units " + json.dumps(units, sort_keys=True)],
        "limits": ["The ASE stress declaration describes the reader's tensor convention."]})
    # A previously attached source declaration carries additional fields. Recompute
    # every measurement against this split, including earlier contradictions.
    attached = manifest.get("label_audit") or {}
    if not isinstance(attached, dict) or not isinstance(attached.get("declared_fields", {}), dict):
        raise ValueError(f"{path}: invalid label_audit record")
    if attached.get("declared_fields"):
        if attached.get("source_sha256") != record["source_sha256"]:
            raise ValueError(f"{path}: attached declaration is bound to a different source SHA-256")
        for field, value in attached["declared_fields"].items():
            previous = record["declared_fields"].get(field)
            if field == "stress.layout" and layout_name(value) is not None:
                value = layout_name(value)
            if previous is not None and previous != value:
                raise ValueError(f"{path}: units conflict with attached declaration for {field}")
            record["declared_fields"][field] = value
        record["attached_declaration_id"] = attached.get("declaration_id")
        record["attached_declaration_sha256"] = attached.get("declaration_sha256")
    return record


def declaration(meta, keys, choices, issues, normalize=str.lower):
    found = {key: meta[key] for key in keys if key in meta}
    if not found:
        return None
    values = [choices.get(normalize(raw)) for raw in found.values()]
    if None in values or len(set(values)) != 1:
        issues.append(f"Unsupported or conflicting declarations {found}")
        return None
    return values[0]


def effective_header(header, fields):
    """Keep the original header as evidence. Compare all aliases before applying an external claim."""
    meta = header.copy()
    conflicts = {}
    def equivalence(units):
        return lambda text: units.get(unit_name(text), unit_name(text))

    for field, keys, normalize in (
        ("energy.unit", ("energy_unit", "energy_units"), equivalence(ENERGY_UNITS)),
        ("force.unit", ("force_unit", "force_units", "forces_unit", "forces_units"), equivalence(FORCE_UNITS)),
        ("stress.unit", ("stress_unit", "stress_units", "virial_unit", "virial_units"), equivalence(STRESS_UNITS)),
        ("cell.unit", ("length_unit", "length_units", "position_unit", "position_units",
                       "cell_unit", "cell_units"), unit_name),
        ("energy.normalization", ("energy_normalization",), lambda s: NORMALIZATIONS.get(s.lower(), s)),
        ("stress.sign", ("stress_sign",), lambda s: s.lower().replace("-", "_")),
        ("stress.shear_factor", ("stress_shear_factor", "voigt_shear_factor"), str),
    ):
        if field not in fields:
            continue
        value = str(fields[field])
        for key in keys:
            if key in header:
                old = str(header[key])
                if field == "stress.shear_factor":
                    different = old not in (value, value + ".0")
                else:
                    different = normalize(old) != normalize(value)
                if different:
                    conflicts[field] = header[key]
                meta.pop(key, None)
        meta[keys[0]] = value
    return meta, conflicts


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
    id_aliases = ("id", "ids", "atom_id", "atom_ids", "index", "indices")
    identity_keys = [k for k in (*id_aliases, "tags", "magmoms") if k in raw]
    excluded = {*FORCE_KEYS, "force_id", "force_ids", "species", "element", "Z", "numbers", "pos", "positions"}
    identity_keys.extend(k for k in raw if k not in excluded and k not in identity_keys and not k.startswith("force_"))
    # A marker attached separately to the force rows can test the assignment.
    # Readback of one marker alone can only test the reader's row order.
    pair = next(((k, "force_" + k) for k in identity_keys if "force_" + k in raw), None)
    if pair is None and first_key(raw, id_aliases) and first_key(raw, ("force_id", "force_ids")):
        pair = first_key(raw, id_aliases), first_key(raw, ("force_id", "force_ids"))
    id_key = pair[0] if pair else next((k for k in identity_keys if len(np.unique(raw[k], axis=0)) == len(values)),
                                       next(iter(identity_keys), None))
    report["identity_property"] = id_key
    if id_key is None:
        report["identity_limit"] = "No stored per-atom identity property"
        return report
    ids = np.asarray(raw[id_key])
    report["distinct_identity_rows"] = int(len(np.unique(ids, axis=0)))
    reader_ids = ase_array(atoms, id_key)
    report["ase_identity_matches_rows"] = reader_ids is not None and same(ids, reader_ids)
    if not report["ase_identity_matches_rows"]:
        issues.append(f"Stored {id_key} differs from ASE atom rows or is unavailable")
        return report
    if pair:
        force_ids = pair[1]
        force_reader_ids = ase_array(atoms, force_ids)
        if not same(raw[force_ids], ids) or force_reader_ids is None or not same(raw[force_ids], force_reader_ids):
            report["independent_ids_match"] = False
            issues.append(f"Independent {force_ids} disagrees with {id_key} or ASE readback")
            return report
    if report["distinct_identity_rows"] != len(values):
        report["identity_limit"] = f"Repeated {id_key} values cannot verify the upstream ordering"
        return report
    if pair:
        report["independent_ids_match"] = True
        report["upstream_atom_assignment"] = f"stored {pair[1]} agrees row-by-row with unique {id_key}"
    if report.get("independent_ids_match") and report["ase_forces_match_rows"]:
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
    result["order"] = tensor_order if result.get("declared_tensor_matches_extxyz") else None
    result["reader_layout"] = "extxyz_3x3_fortran"
    result["tensor_order_evidence"] = "ASE uses Fortran layout; serialized transpose is unobservable on symmetric tensors"
    packed = np.array([matrix[INDICES[axis]] for axis in VOIGT])
    if key == "stress":
        try:
            ase_stress = atoms.get_stress(voigt=True, apply_constraint=False) if atoms is not None else None
        except (RuntimeError, ValueError, KeyError):
            ase_stress = None
        result["ase_voigt_matches_stored_tensor"] = ase_stress is not None and same(packed, ase_stress)
        if ase_stress is not None and np.shape(ase_stress) == (6,):
            result["ase_voigt_max_abs_error"] = float(np.max(np.abs(packed - ase_stress)))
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
    result["matching_shear_factors"] = matches
    if matches:
        # Distinguish the six unique tensor axes, never the serialized members
        # of a symmetric off-diagonal pair.
        distinct = all(not math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-10)
                       for x, y in itertools.combinations(observed, 2))
        result["distinguishable_six_axes"] = distinct
        if distinct or order:
            result["verified_six_order"] = candidate_order
        result["shear_factor"] = matches[0] if len(matches) == 1 else declared_factor
        if declared_factor is not None and declared_factor not in matches:
            issues.append("Independent six-vector disagrees with the declared shear factor")
    else:
        issues.append("Independent six-vector disagrees with the stored tensor and named order")
    return result, matrix


def inspect_frame(index, n, header, rows, declared_fields=None):
    raw_meta = header_fields(header)
    declared_fields = declared_fields or {}
    meta, conflicts = effective_header(raw_meta, declared_fields)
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
        conflicts["energy.normalization"] = key_normalization
        issues.append("Energy key conflicts with energy_normalization")
    elif normalization is None:
        normalization = key_normalization
    ase_total = (normalization is None and energy_unit is not None and
                 energy_key in ("energy", "free_energy") and "energy_normalization" not in meta)
    if ase_total:
        normalization = "total"
    sign = declaration(meta, ("stress_sign",), SIGNS, issues, lambda s: s.lower().replace("-", "_"))
    length_keys = ("length_unit", "length_units", "position_unit", "position_units", "cell_unit", "cell_units")
    length = declaration(meta, length_keys,
                         {"a": "A"}, issues, unit_name)
    if not any(key in meta for key in length_keys):
        length = "A"  # ASE extxyz geometry convention
    if not length:
        issues.append("Uncalibrated cell length conflicts with extxyz angstrom geometry")
    energy = float(meta[energy_key]) if energy_key else None
    basis = "explicit key or energy_normalization header" if normalization else None
    if ase_total:
        basis = "ASE per-structure " + energy_key + " label"
    if "energy.normalization" in declared_fields:
        basis = "digest-bound source declaration"
    bounds = None
    range_source = None
    if "energy_per_atom_range_eV" in meta:
        limits = np.array(re.split(r"[\s,]+", meta["energy_per_atom_range_eV"].strip()), dtype=float)
        if limits.size == 2 and np.isfinite(limits).all() and limits[0] <= limits[1]:
            bounds = limits.tolist()
            range_source = meta.get("energy_per_atom_range_source")
        else:
            issues.append("Invalid declared energy_per_atom_range_eV interval")
    sanity = {"range_eV_per_atom": bounds, "source": range_source,
              "basis": "declared energy unit" if energy_unit else "conditional eV hypothesis"}
    if bounds is not None and energy is not None:
        lo, hi = bounds
        scale = energy_unit[1] if energy_unit else 1.
        total_ok = lo <= energy * scale / n <= hi
        per_atom_ok = lo <= energy * scale <= hi
        sanity.update(raw_as_total_in_range=total_ok, raw_as_per_atom_in_range=per_atom_ok)
        if range_source and normalization is not None and total_ok != per_atom_ok and not (
                total_ok if normalization == "total" else per_atom_ok):
            issues.append("Energy normalization disagrees with applicable per-atom sanity interval")
            basis = "conflicting key/declaration and magnitude evidence"
        elif (range_source and energy_key == "energy" and total_ok and not per_atom_ok and normalization is None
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
    geometries = {"determinant": det, "ase_determinant": float(np.linalg.det(atoms.cell.array)) if atoms is not None else None,
                  "volume": abs(det) if det is not None else None,
                  "handedness": None if det is None else ("right" if det > 0 else "left" if det < 0 else "singular"),
                  "pbc": pbc, "pbc_header": meta.get("pbc"), "length_unit": length}
    declarations = {k: v for k, v in raw_meta.items() if "unit" in k or k in
                    ("stress_sign", "stress_shear_factor", "voigt_shear_factor", "stress_order",
                     "stress_voigt_order", "stress_tensor_order", "voigt_order", "energy_normalization",
                     "energy_per_atom_range_eV", "energy_per_atom_range_source", "cell_handedness", "stress_layout")}
    for field, key in (("cell.handedness", "cell_handedness"), ("stress.layout", "stress_layout")):
        header_value = raw_meta.get(key)
        if field == "stress.layout" and key in raw_meta:
            header_value = layout_name(header_value) or header_value
        if field in declared_fields and key in raw_meta and header_value != declared_fields[field]:
            conflicts[field] = raw_meta[key]
    record = {"index": index, "atom_count": n, "composition": composition, "cell": geometries,
              "header_declarations": declarations, "header_conflicts": conflicts,
              "energy": energy_result, "forces": forces, "stress": stress,
              "has_energy": energy_key is not None, "has_forces": force_key is not None,
              "has_stress": stress_key is not None, "issues": issues}
    regression = None
    if (energy is not None and math.isfinite(energy) and matrix is not None and np.isfinite(matrix).all()
            and det is not None and math.isfinite(det) and det != 0 and pbc == [True, True, True]):
        scale = energy_unit[1] if energy_unit else 1.
        regression = {"composition": composition, "energy": energy * scale * (n if normalization == "per_atom" else 1),
                      "stress": matrix.ravel().tolist(), "lattice": lattice.tolist()}
    return record, regression


# Boundaries are halfway between neighbouring candidate scales in log space.
# Mirror the edge half-gaps about the two end candidates. A tie casts no vote.
UNIT_BOUNDARIES = (1 / math.sqrt(GPA), math.sqrt(GPA), math.sqrt(GPA * (10 * GPA)), 10 * GPA * math.sqrt(10))


def unit_discriminator(slope):
    """Classify the magnitude of the raw trace/dE/dV slope by physical unit."""
    if slope is None or not math.isfinite(slope):
        return None
    magnitude = abs(slope)
    for lower, upper, unit in zip(UNIT_BOUNDARIES, UNIT_BOUNDARIES[1:], ("eV/A^3", "GPa", "kBar")):
        if lower < magnitude < upper:
            return unit
    return None


MIN_VOTE_FRAMES = 30
MIN_VOLUME_SPAN = 0.01
MIN_ABS_CORRELATION = LABEL_GATE_MIN_ABS_CORRELATION


def unanimous(values):
    if not values or values[0] is None or any(value != values[0] for value in values):
        return None
    return values[0]


def fit_or_reason(samples):
    try:
        return stress_volume_consistency(samples), None
    except (ValueError, ArithmeticError) as exc:
        return {}, str(exc)


def slope_unit(slope, is_virial):
    unit = unit_discriminator(slope)
    return ("eV" if unit == "eV/A^3" else None) if is_virial else unit


def alternate_energy_units(records, k, is_virial, stress_unit, normalization):
    """Require both a reference-energy interval and an independent EOS ratio."""
    declared = unanimous([f["energy"]["unit"] for f in records])
    scales = dict(ENERGY_UNITS.values())
    if declared not in scales or slope_unit(k, is_virial) == stress_unit:
        return []
    bounded = [(f["energy"]["raw"] / (f["atom_count"] if normalization == "total" else 1),
                f["energy"]["sanity"]["range_eV_per_atom"]) for f in records
               if f["energy"]["raw"] is not None and f["energy"]["sanity"].get("source") and f["energy"]["sanity"].get("range_eV_per_atom")]
    if not bounded or all(lo <= e * scales[declared] <= hi for e, (lo, hi) in bounded):
        return []
    supported = []
    for candidate, factor in scales.items():
        corrected = k * scales[declared] / factor
        if (candidate != declared and slope_unit(corrected, is_virial) == stress_unit
                and all(lo <= e * factor <= hi for e, (lo, hi) in bounded)):
            supported.append({"unit": candidate, "corrected_slope": corrected, "reference_frames": len(bounded)})
    return supported


def group_report(composition, records, samples):
    """Fit every feasible group, but count only sufficiently informative fits."""
    volume = [abs(float(np.linalg.det(np.reshape(s["lattice"], (3, 3))))) for s in samples]
    span = (max(volume) - min(volume)) / float(np.mean(volume)) if volume else None
    fit, failure = fit_or_reason(samples)
    divided = [dict(s, stress=[x/v for x in s["stress"]]) for s, v in zip(samples, volume)]
    virial, virial_failure = fit_or_reason(divided)
    vk = virial.get("slope_trace_over_dEdV")
    vr = virial.get("correlation")
    virial_matches = (vk is not None and math.isfinite(vr) and abs(vr) >= MIN_ABS_CORRELATION and
                      vr * vk > 0 and unit_discriminator(vk) == "eV/A^3")
    is_virial = all(f["stress"]["key"] == "virial" for f in records)
    tested = virial if is_virial else fit
    k = tested.get("slope_trace_over_dEdV")
    r = tested.get("correlation")
    abstain = []
    if len(samples) < MIN_VOTE_FRAMES:
        abstain.append(f"fewer than {MIN_VOTE_FRAMES} usable frames")
    if span is None or span < MIN_VOLUME_SPAN:
        abstain.append("relative volume span below 1%")
    if r is None or not math.isfinite(r) or abs(r) < MIN_ABS_CORRELATION:
        abstain.append(f"absolute fit correlation below {MIN_ABS_CORRELATION:g} or unavailable")
    if failure:
        abstain.append(failure)
    energy_known = all(f["energy"]["unit"] and f["energy"]["normalization"] for f in records)
    length_known = all(f["cell"]["length_unit"] == "A" and "cell.unit" not in f.get("header_conflicts", {})
                       for f in records)
    calibrated = energy_known and length_known
    unit = unit_discriminator(k)
    if k is not None and r is not None and math.isfinite(r) and k*r > 0:
        sign = "tensile_positive" if k > 0 else "compressive_positive"
    else:
        sign = None
    hypothesis = sign + "_" + unit if unit and sign else "unrecognized"
    if is_virial:
        unit = "eV" if virial_matches else None
        hypothesis = sign + "_virial_eV" if unit and sign else "unrecognized"
    elif unit is None and virial_matches:
        hypothesis = "candidate_virial_eV"
    declared_unit = unanimous([f["stress"]["declared_unit"] for f in records])
    declared_sign = unanimous([f["stress"]["declared_sign"] for f in records])
    votes = {}
    on_boundary = k is not None and abs(k) in UNIT_BOUNDARIES
    if not abstain and calibrated:
        votes["stress.sign"] = sign
        if not on_boundary:
            votes["stress.unit"] = unit
    bad = [name for name, claim in (("stress.unit", declared_unit), ("stress.sign", declared_sign))
           if name in votes and (votes[name] is None or (claim is not None and votes[name] != claim))]
    if abstain:
        vote = "abstain"
    elif bad:
        vote = "contradict"
    elif not calibrated or declared_unit is None or declared_sign is None or on_boundary:
        vote = "conditional"
    else:
        vote = "agree"
    expected = {"eV/A^3": 1., "GPa": GPA, "kBar": 10*GPA, "eV": 1. if is_virial else None}.get(declared_unit)
    if expected is not None and declared_sign == "compressive_positive":
        expected = -expected
    ratio = k / expected if k is not None and expected and declared_sign else None
    report = {
        "composition": dict(composition), "frames": len(records), "frames_used": len(samples),
        **fit, "slope_trace_over_dEdV": fit.get("slope_trace_over_dEdV"), "correlation": fit.get("correlation"),
        "volume_span_fraction": span, "eligible": not abstain, "calibrated": calibrated, "abstention_reasons": abstain,
        "vote": vote, "votes": votes, "convention": hypothesis, "unit": votes.get("stress.unit"),
        "sign": votes.get("stress.sign"), "status": ("insufficient" if abstain else
                                                    "resolved" if vote == "agree" else "unresolved"),
        "issues": [f"Eligible fit contradicts {name}" for name in bad],
        "energy_basis": ("declared energy scale converted to total eV" if energy_known else
                         "conditional: unknown energy unit treated as eV and unknown normalization as total"),
        "volume_basis": "abs(det(row-vector cell)) in A^3" if length_known else "conditional angstrom hypothesis",
        "virial_hypothesis": {"slope": vk, "correlation": vr, "compatible": virial_matches, "failure": virial_failure},
        "vote_slope": k, "vote_correlation": r,
        "unit_discriminator": {"raw_slope_magnitude": abs(k) if k is not None else None,
                               "geometric_boundaries": list(UNIT_BOUNDARIES), "candidate": unit},
        "eos_consistency": {"expected_slope": expected if declared_sign else None, "slope_over_expected": ratio,
                            "relative_deviation": ratio - 1 if ratio is not None else None,
                            "estimator_limit": "The quadratic E(V) fit across a volume range estimates derivatives. "
                                               "Its slope can be biased by anharmonicity and structural changes; "
                                               "unit discrimination does not validate local dE/dV."},
    }
    # For exact composition N is fixed: changing total to per-atom multiplies
    # E and its derivative by N. Compare both slope magnitudes with the same
    # declared stress scale; the energy zero cancels from this check.
    normalization = unanimous([f["energy"]["normalization"] for f in records])
    if not abstain and calibrated and normalization and declared_unit and k is not None and not on_boundary:
        n = sum(dict(composition).values())
        alt_k = k / n if normalization == "total" else k * n
        alt_unit = slope_unit(alt_k, is_virial)
        report.update(tested_normalization=normalization, alternate_normalization_slope=alt_k)
        declared_energy_unit = unanimous([f["energy"]["unit"] for f in records])
        scales = dict(ENERGY_UNITS.values())
        if declared_energy_unit in scales:
            trial_slopes = {candidate: k * scales[declared_energy_unit] / scale for candidate, scale in scales.items()}
            report["slopes_by_energy_unit_at_tested_normalization"] = trial_slopes
            matches = [candidate for candidate, slope in trial_slopes.items()
                       if slope_unit(slope, is_virial) == declared_unit]
            if matches == [declared_energy_unit]:
                votes["energy.unit"] = declared_energy_unit
        if abs(alt_k) not in UNIT_BOUNDARIES and (unit == declared_unit) != (alt_unit == declared_unit):
            votes["energy.normalization"] = (normalization if unit == declared_unit else
                                             "per_atom" if normalization == "total" else "total")
            if votes["energy.normalization"] != normalization:
                report.update(status="unresolved", vote="contradict")
                report["issues"].append("Alternate energy normalization matches the declared stress scale")
                key = "raw_as_total_in_range" if normalization == "total" else "raw_as_per_atom_in_range"
                other = "raw_as_per_atom_in_range" if normalization == "total" else "raw_as_total_in_range"
                bounded = [f["energy"]["sanity"] for f in records if key in f["energy"]["sanity"] and f["energy"]["sanity"]["source"]]
                if bounded and all(s[other] for s in bounded) and any(not s[key] for s in bounded):
                    votes.pop("stress.unit", None)
                    report["unit"] = None
                    report["issues"] = [s for s in report["issues"] if s != "Eligible fit contradicts stress.unit"]
                    report["corrected_normalization_hypothesis"] = {
                        "normalization": votes["energy.normalization"], "slope": alt_k, "stress_unit": alt_unit,
                        "reference_frames": len(bounded),
                        "basis": "Independent E/N range supports alternate normalization. Raw slope conditional on rejected scale."}
        alternatives = alternate_energy_units(records, k, is_virial, declared_unit, normalization)
        if len(alternatives) == 1 and "corrected_normalization_hypothesis" not in report:
            report["corrected_energy_unit_hypothesis"] = alternatives[0]
            votes["energy.unit"] = alternatives[0]["unit"]
            votes.pop("stress.unit", None)
            report.update(unit=None, vote="contradict", status="unresolved")
            report["issues"] = [s for s in report["issues"] if s != "Eligible fit contradicts stress.unit"]
            report["issues"].append("An alternate energy unit alone restores the reference range and hydrostatic scale")
    return report


def field_claims(result):
    """Read declarations independently of whether measured values agree."""
    frames = result["frames"]
    fields = {
        "energy.unit": ("energy", "unit"), "energy.normalization": ("energy", "normalization"),
        "force.unit": ("forces", "unit"), "stress.unit": ("stress", "declared_unit"),
        "stress.sign": ("stress", "declared_sign"), "stress.shear_factor": ("stress", "declared_shear_factor"),
    }
    claims = {}
    for key, (section, prop) in fields.items():
        values = [f[section].get(prop) for f in frames]
        if key == "energy.normalization":
            values = [f["header_declarations"].get("energy_normalization", value) for f, value in zip(frames, values)]
        claims[key] = unanimous(values)
    orders = []
    for frame in frames:
        stress = frame["stress"]
        if "stress_layout" in frame["header_declarations"]:
            declared = frame["header_declarations"]["stress_layout"]
            orders.append(layout_name(declared) or declared)
        elif stress.get("declared_tensor_order"):
            orders.append("symmetric_3x3")
        elif stress.get("stored_count") == 6 and stress.get("declared_voigt_order"):
            orders.append(stress["declared_voigt_order"])
        else:
            orders.append(None)
    claims["stress.layout"] = unanimous(orders)
    claims["force.atom_order"] = "stored_atom_rows" if any(
        f["forces"].get("independent_ids_match") is not None for f in frames) else None
    claims["cell.handedness"] = unanimous([f["header_declarations"].get("cell_handedness") for f in frames])
    claims.update(result.get("declared_fields", {}))
    return claims


def verdict(claim, measured, *, contradiction=None, insufficient=None, reason):
    if claim is None:
        status, reason = "undeclared", "No common applicable source declaration"
    elif contradiction:
        status, reason = "contradicted", contradiction
    elif insufficient:
        status, reason = "insufficient", insufficient
    else:
        status = "resolved"
    return {"status": status, "declared": claim, "measured": measured, "reason": reason}


def eos_verdict(key, claim, groups):
    votes = [{"composition": g["composition"], "frames": g["frames_used"],
              "slope": g["vote_slope"], "correlation": g["vote_correlation"],
              "measured": g["votes"][key]} for g in groups if key in g["votes"]]
    disagree = [v for v in votes if claim is not None and v["measured"] != claim]
    outcome = verdict(claim, {"votes": votes, "abstaining_groups": sum(not g["eligible"] for g in groups)},
                      contradiction="Eligible hydrostatic slope conflicts with the declared convention" if disagree else None,
                      insufficient="No eligible calibrated composition vote" if not votes else None,
                      reason="Eligible calibrated hydrostatic votes agree with the source declaration")
    outcome["allow_source_votes"] = (bool(groups) and all(g["calibrated"] and not g["eligible"] for g in groups)
                                     and outcome["status"] == "insufficient")
    return outcome


def finite_extent(records, section, field, metric):
    return [f[section][field][metric] for f in records if metric in f[section].get(field, {})
            and math.isfinite(f[section][field][metric])]


def measure_fields(result):
    frames, groups = result["frames"], result["groups"]
    count = len(frames)
    claims = field_claims(result)
    outcomes = {key: eos_verdict(key, claims[key], groups) for key in ("stress.sign", "stress.unit")}
    energies = [f["energy"] for f in frames]
    finite_energy = sum(e["raw"] is not None and math.isfinite(e["raw"]) for e in energies)
    total_claim = claims["energy.normalization"]
    ranges = [e["sanity"] for e in energies if "raw_as_total_in_range" in e["sanity"] and e["sanity"]["source"]]
    test_key = {"total": "raw_as_total_in_range", "per_atom": "raw_as_per_atom_in_range"}.get(total_claim)
    alternate_key = ("raw_as_per_atom_in_range" if test_key == "raw_as_total_in_range" else "raw_as_total_in_range")
    range_fail = sum(not r[test_key] and r[alternate_key] for r in ranges) if test_key else 0
    decisive = sum(r["raw_as_total_in_range"] != r["raw_as_per_atom_in_range"] for r in ranges)
    norm_votes = [g["votes"]["energy.normalization"] for g in groups if "energy.normalization" in g["votes"]]
    implied_per_atom = [e["per_atom_eV"] for e in energies if e.get("per_atom_eV") is not None]
    energy_measure = {"finite_frames": finite_energy, "frames": count, "raw_energy": result["summary"]["raw_energy"],
                      "raw_divided_by_n": result["summary"]["raw_energy_divided_by_n"],
                      "per_atom_eV": stats(implied_per_atom), "reference_frames": len(ranges),
                      "total_in_range": sum(r["raw_as_total_in_range"] for r in ranges),
                      "per_atom_in_range": sum(r["raw_as_per_atom_in_range"] for r in ranges),
                      "declared_normalization_out_of_range": range_fail, "decisive_reference_frames": decisive}
    norm_conflict = ((total_claim is not None and any(v != total_claim for v in norm_votes)) or range_fail or
                     any("Energy key conflicts with energy_normalization" in f["issues"] for f in frames))
    outcomes["energy.normalization"] = verdict(
        total_claim, dict(energy_measure, eligible_normalization_votes=norm_votes),
        contradiction="Per-atom reference, explicit energy key or alternate E(V) scaling contradicts normalization"
        if norm_conflict else None,
        insufficient="No reference range or informative total versus per-atom slope comparison"
        if not (decisive or norm_votes) or finite_energy != count else None,
        reason="E/N magnitude or competing total and per-atom slopes corroborate the normalization")
    # Dimensional closure constrains a ratio; it does not independently set
    # energy and pressure scales in a file without an absolute declaration.
    corroborating = [g for g in groups if claims["energy.unit"] is not None
                     and g["votes"].get("energy.unit") == claims["energy.unit"]]
    corrected_norm = sum("corrected_normalization_hypothesis" in g for g in groups)
    alternatives = [g["corrected_energy_unit_hypothesis"] for g in groups if "corrected_energy_unit_hypothesis" in g]
    outcomes["energy.unit"] = verdict(
        claims["energy.unit"], dict(energy_measure, compatible_stress_scale_votes=len(corroborating),
                                   curvature_evidence=[{"composition": g["composition"], "slope": g["vote_slope"],
                                       "alternate_normalization_slope": g["alternate_normalization_slope"]}
                                       for g in corroborating],
                                   corroborating_corrected_normalization_groups=corrected_norm,
                                   alternate_unit_measurements=alternatives),
        contradiction="An eligible EOS slope and an independent energy interval uniquely corroborate a different energy unit"
        if alternatives else None,
        insufficient="No eligible hydrostatic curvature measurement distinguishes the declared energy scale"
        if not count or finite_energy != count or not (corroborating or corrected_norm) else None,
        reason="Relative to the declared stress and length units, an eligible E(V) slope identifies the energy scale.")
    for key in ("energy.normalization", "energy.unit"):
        outcomes[key]["allow_source_votes"] = (outcomes[key]["status"] == "insufficient" and count > 0
            and finite_energy == count and not range_fail and not any(g["eligible"] for g in groups))

    forces = [f["forces"] for f in frames]
    peaks = finite_extent(frames, "forces", "magnitudes", "max")
    shapes = sum(f["forces"].get("shape") == [f["atom_count"], 3] for f in frames)
    reader = sum(f.get("ase_forces_match_rows") is True for f in forces)
    bad_order = sum(f.get("ase_identity_matches_rows") is False or f.get("independent_ids_match") is False
                    for f in forces)
    force_factor = dict(FORCE_UNITS.values()).get(claims["force.unit"])
    force_evidence = {"shape_N_by_3_frames": shapes, "finite_magnitude_frames": len(peaks),
                      "reader_agrees_frames": reader, "max_norm_raw": max(peaks, default=None),
                      "max_norm_eV_per_A_under_declaration":
                          max(peaks) * force_factor if peaks and force_factor is not None else None}
    outcomes["force.unit"] = verdict(
        claims["force.unit"], force_evidence,
        insufficient="Finite Nx3 force vectors and matching ASE rows are required"
        if not count or shapes != count or len(peaks) != count or reader != count else None,
        reason="Stored and ASE force magnitudes come from the same numbers. The absolute unit has no independent calibration.")
    if outcomes["force.unit"]["status"] == "resolved":
        outcomes["force.unit"]["status"] = "declaration_only"

    paired_ids = sum(f.get("independent_ids_match") is True for f in forces)
    order = {"declared": claims["force.atom_order"], "measured": {"frames": count, "reader_agrees_frames": reader,
             "matching_independent_id_frames": paired_ids, "identity_mismatch_frames": bad_order}}
    if bad_order or any(f.get("ase_forces_match_rows") is False for f in forces):
        order.update(status="contradicted", reason="Stored atom/force identifiers or ASE force rows disagree")
    elif count and paired_ids == count and reader == count:
        order.update(status="resolved", reason="Independent force identifiers match unique atom identifiers in every row")
    else:
        order.update(status="unverifiable", reason="Force readback and atom properties alone cannot identify the upstream force assignment")
    outcomes["force.atom_order"] = order

    matrices = [f["stress"] for f in frames]
    widths = Counter(s.get("stored_count", 0) for s in matrices)
    readback = sum(s.get("ase_voigt_matches_stored_tensor", s.get("ase_stored_tensor_matches",
                   s.get("ase_stored_vector_matches"))) is True for s in matrices)
    nonsymmetric = sum(s.get("symmetric") is False for s in matrices)
    bad_layout = any(s.get("declared_tensor_matches_extxyz") is False for s in matrices)
    layout = claims["stress.layout"]
    width = 6 if (isinstance(layout, list) and len(layout) == 6) or "voigt" in str(layout).lower() else 9
    supported_layout = (layout in ("symmetric_3x3", "voigt_6")
                        or isinstance(layout, list) and len(layout) in (6, 9))
    paired = [s for s in matrices if s.get("six_key")]
    bad_pairs = sum(s.get("ase_auxiliary_six_matches") is False or not s.get("matching_shear_factors") for s in paired)
    pair_orders = [s["verified_six_order"] for s in paired if s.get("verified_six_order")]
    bad_layout = bad_layout or bool(pair_orders and not unanimous(pair_orders)) or bad_pairs > 0
    outcomes["stress.layout"] = verdict(
        layout, {"stored_widths": dict(widths), "symmetric_matrices": sum(s.get("symmetric") is True for s in matrices),
                 "ase_matches": readback, "compared_independent_six_vectors": len(paired), "six_vector_conflicts": bad_pairs,
                 "max_abs_asymmetry": max((s["max_asymmetry"] for s in matrices if "max_asymmetry" in s), default=None),
                 "max_abs_ase_packing_error": max((s["ase_voigt_max_abs_error"] for s in matrices
                                                    if s.get("ase_voigt_max_abs_error") is not None), default=None)},
        contradiction="Stored width, symmetry, axis order or auxiliary vector conflicts with the declared layout"
        if nonsymmetric or bad_layout or (layout is not None and any(w != width for w in widths)) else None,
        insufficient="Explicit layout or raw-to-ASE tensor comparison unavailable"
        if not supported_layout or not count or readback != count else None,
        reason="The separate named six-vector agrees with the observable symmetric tensor components. "
               "Serialization transpose is unobservable.")
    layout_verdict = outcomes["stress.layout"]
    if layout_verdict["status"] == "resolved" and (len(paired) != count or
            not any(s.get("distinguishable_six_axes") for s in paired)):
        layout_verdict.update(status="declaration_only",
                              reason="Symmetry and raw/ASE agreement are representation checks; no independent "
                                     "axis-distinguishing six-vector corroborates every stored layout.")
    factor = claims["stress.shear_factor"]
    shear_errors = {"1": [], "2": []}
    compared, disagrees, discernible = 0, 0, 0
    for s in paired:
        errors = s.get("six_vs_matrix_max_abs_error_by_shear_factor")
        if not errors or factor is None or str(factor) not in errors:
            continue
        compared += 1
        for hypothesis in shear_errors:
            shear_errors[hypothesis].append(errors[hypothesis])
        matches = factor in s.get("matching_shear_factors", [])
        other = "2" if factor == 1 else "1"
        if matches and errors[other] > errors[str(factor)] + 1e-10:
            discernible += 1
        disagrees += int(not matches)
    outcomes["stress.shear_factor"] = verdict(
        factor, {"compared_frames": compared, "distinguishable_nonzero_frames": discernible,
                 "disagreeing_frames": disagrees, "independent_six_vectors": len(paired),
                 "max_abs_error_by_factor": {k: max(errs, default=None) for k, errs in shear_errors.items()}},
        contradiction="Declared shear factor conflicts with a measured packed shear" if disagrees else None,
        insufficient="Independent six-vector was present but could not be compared" if len(paired) != compared else None,
        reason="The independently stored six-vector corroborates the shear factor relative to the raw matrix.")
    shear_verdict = outcomes["stress.shear_factor"]
    if shear_verdict["status"] == "resolved" and (not discernible or compared < count):
        shear_verdict.update(status="declaration_only", reason="A distinguishable independent six-vector is absent. "
                             "ASE packs the same stored components and cannot test their physical shear scale.")

    determinants = [f["cell"]["determinant"] for f in frames if f["cell"]["determinant"] is not None]
    handed = claims["cell.handedness"]
    direct = unanimous([f["cell"]["handedness"] for f in frames])
    basis = "explicit cell convention"
    if handed is None:
        basis = "signed determinant of ordered Lattice vectors"
    ase_determinants = [f["cell"].get("ase_determinant") for f in frames]
    verified = sum(ase_det is not None and f["cell"]["determinant"] is not None and
                   math.isclose(ase_det, f["cell"]["determinant"], rel_tol=1e-8, abs_tol=1e-10)
                   and (ase_det > 0) == (f["cell"]["determinant"] > 0)
                   for f, ase_det in zip(frames, ase_determinants))
    cell_evidence = {"handedness": direct, "determinant": stats(determinants), "positive": sum(v > 0 for v in determinants),
                     "negative": sum(v < 0 for v in determinants), "zero": sum(v == 0 for v in determinants),
                     "ase_determinants": stats([v for v in ase_determinants if v is not None]),
                     "ase_determinant_matches": verified}
    verdict_cell = verdict(handed, cell_evidence, contradiction="Signed determinant contradicts declared handedness"
                           if handed and any(f["cell"]["handedness"] != handed for f in frames) else None,
                           insufficient="Need finite nonsingular cell and agreeing ASE determinants" if not count or
                           verified < count or cell_evidence["zero"] else None,
                           reason="Signed row-cell and ASE readback determinants agree with declared handedness")
    if handed is None and direct in ("right", "left") and verified == count and not cell_evidence["zero"]:
        verdict_cell.update(status="resolved", reason="Handedness is directly observable from the signed determinants")
    verdict_cell["declaration_basis"] = basis
    outcomes["cell.handedness"] = verdict_cell
    for name, section, key in (("energy.unit", "energy", "unit"), ("energy.normalization", "energy", "normalization"),
                               ("force.unit", "forces", "unit"), ("stress.unit", "stress", "declared_unit"),
                               ("stress.sign", "stress", "declared_sign"),
                               ("stress.shear_factor", "stress", "declared_shear_factor")):
        counts = Counter(f[section][key] for f in frames if f[section].get(key) is not None)
        if len(counts) > 1 and name not in result.get("declared_fields", {}):
            outcomes[name].update(status="contradicted", declared=list(counts), allow_source_votes=False,
                                  reason="Stored declarations require conflicting file-wide conversions")
            outcomes[name]["measured"]["frame_values"] = dict(counts)
    for name, outcome in outcomes.items():
        sources = (result.get("declaration") or {}).get("conflicting_declarations", {}).get(name)
        if sources:
            outcome.update(status="contradicted", reason="Explicit and split-manifest claims disagree. "
                           "The measurements below were evaluated against the explicit claim.",
                           allow_source_votes=False)
            outcome["measured"]["conflicting_declarations"] = sources
        conflicts = [str(f["header_conflicts"][name]) for f in frames if name in f.get("header_conflicts", {})]
        if conflicts:
            outcome.update(status="contradicted", reason="Stored header conflicts with source declaration",
                           allow_source_votes=False)
            counts = Counter(conflicts)
            outcome["measured"]["conflicting_headers"] = {
                "frames": len(conflicts), "distinct_values": len(counts), "most_common": dict(counts.most_common(8))}
    return outcomes


def finish_file(result):
    fields = result["field_verdicts"]
    def accepted(key):
        v = fields[key]
        return v["declared"] if v["status"] in ("resolved", "declaration_only") else None

    frames = result["frames"]
    energy = {"key": unanimous([f["energy"]["key"] for f in frames]),
              "unit": accepted("energy.unit"), "normalization": accepted("energy.normalization")}
    energy["factor_to_eV"] = dict(ENERGY_UNITS.values()).get(energy["unit"])
    force = {"key": unanimous([f["forces"]["key"] for f in frames]), "unit": accepted("force.unit"),
             "unit_basis": fields["force.unit"]["status"], "atom_order": accepted("force.atom_order")}
    force["factor_to_eV_per_A"] = dict(FORCE_UNITS.values()).get(force["unit"])
    matrices = [f["stress"] for f in frames]
    stress = {"key": unanimous([s["key"] for s in matrices]), "unit": accepted("stress.unit"),
              "sign": accepted("stress.sign"), "order": accepted("stress.layout"),
              "order_basis": fields["stress.layout"]["status"], "shear_factor": accepted("stress.shear_factor"),
              "shear_factor_basis": fields["stress.shear_factor"]["status"],
              "voigt_order": unanimous([s.get("verified_six_order") or s.get("declared_voigt_order")
                                        for s in matrices if s.get("six_key") or s.get("stored_count") == 6])}
    scale = dict(STRESS_UNITS.values()).get(stress["unit"])
    stress["factor_to_tensile_eV_per_A3"] = ((-1 if stress["sign"] == "compressive_positive" else 1) * scale
                                            if scale is not None and stress["sign"] else None)
    if stress["unit"] == "eV" and stress["key"] == "virial" and stress["sign"]:
        stress["conversion_to_tensile_eV_per_A3"] = ("-" if stress["sign"] == "compressive_positive" else "") + "virial / abs(det(cell_A))"
    result["conversion"] = {"energy": energy, "forces": force, "stress": stress,
                            "cell": {"handedness": fields["cell.handedness"]["measured"]["handedness"]
                                                  if fields["cell.handedness"]["status"] == "resolved" else None}}
    issues = list(result["data_issues"])
    for name, value in fields.items():
        if value["status"] not in ("resolved", "declaration_only", "unverifiable"):
            issues.append(f"{name} {value['status']}: {value['reason']}")
    for name, source in (("energy", energy), ("force", force), ("stress", stress)):
        if source["key"] is None:
            issues.append(f"No file-wide {name} key")
    result["issues"] = issues
    if result["status"] != "error":
        qualified = any(v["status"] in ("declaration_only", "unverifiable") for v in fields.values())
        result["status"] = "unresolved" if issues else "declaration_only" if qualified else "resolved"
    for group in result["groups"]:
        if not group["eligible"]:
            group["inherited_claims"] = {field: fields[field]["declared"] for field in ("stress.unit", "stress.sign")}
            if not (stress["unit"] and stress["sign"]):
                continue
            group.update(inherited=True, unit=stress["unit"], sign=stress["sign"])
            group["inherited_from"] = fields["stress.unit"]["measured"].get("source_votes") or [
                g["composition"] for g in result["groups"] if "stress.unit" in g["votes"]]


def inherit_source_votes(files):
    """Reuse only eligible evidence among verified members of one source.

    Caller verifies membership before invoking this function. Files with
    mismatched declarations or independent contradictory measurements retain
    their own verdicts. Inherited groups remain abstentions in the vote count.
    """
    for field in ("energy.unit", "energy.normalization", "stress.unit", "stress.sign"):
        peers = [f for f in files if f["status"] != "error"]
        if any(f["field_verdicts"][field]["status"] == "contradicted" for f in peers):
            continue
        donors = [f for f in peers if f["field_verdicts"][field]["status"] == "resolved"
                  and any(field in g["votes"] for g in f["groups"])]
        for entry in peers:
            target = entry["field_verdicts"][field]
            if target["status"] != "insufficient" or not target.get("allow_source_votes"):
                continue
            if not donors or any(f["field_verdicts"][field]["declared"] != target["declared"] for f in donors):
                continue
            target["measured"]["source_votes"] = [
                {"sha256": donor["sha256"], "path": donor["path"], "composition": g["composition"],
                 "frames": g["frames_used"], "slope": g["vote_slope"], "correlation": g["vote_correlation"]}
                for donor in donors for g in donor["groups"] if field in g["votes"]]
            target.update(status="resolved", reason="Eligible groups in verified members of this source support the declaration")
    for entry in files:
        finish_file(entry)


def file_summary(result, regressions):
    records = result["frames"]
    buckets = defaultdict(list)
    for frame, regression in zip(records, regressions):
        buckets[tuple(frame["composition"].items())].append((frame, regression))
    for composition, rows in buckets.items():
        result["groups"].append(group_report(composition, [row[0] for row in rows],
                                              [row[1] for row in rows if row[1] is not None]))
    energies = [f["energy"]["raw"] for f in records if f["energy"]["raw"] is not None]
    per_atom = [f["energy"]["raw_divided_by_n"] for f in records if f["energy"]["raw"] is not None]
    result["summary"] = {
        "complete_frames": len(records), "label_counts": {k: sum(f["has_" + k] for f in records)
                                                         for k in ("energy", "forces", "stress")},
        "raw_energy": stats(energies), "raw_energy_divided_by_n": stats(per_atom),
        "total_energy_eV": stats([f["energy"]["total_eV"] for f in records if "total_eV" in f["energy"]]),
        "per_atom_energy_eV": stats([f["energy"]["per_atom_eV"] for f in records if "per_atom_eV" in f["energy"]])}
    result["field_verdicts"] = measure_fields(result)
    result["data_issues"] = list(result["issues"])
    limitations = []
    for note, n in Counter(f["forces"]["identity_limit"] for f in records if "identity_limit" in f["forces"]).items():
        limitations.append(f"{n} frame(s): {note}")
    for reason, n in Counter(reason for frame in records for reason in dict.fromkeys(frame["issues"])).items():
        if reason.startswith(("Atom ordering not verifiable", "Upstream force assignment not verifiable")):
            limitations.append(f"{n} frame(s): {reason}")
        else:
            result["data_issues"].append(f"{n} frame(s): {reason}")
    result["limitations"] = limitations
    finish_file(result)


EVIDENCE = {
    "geometry": "raw lattice rows vs ASE cell, signed determinant and absolute volume, ASE PBC flags",
    "energy": "raw E and E/N are descriptive. Eligible EOS curvature compares the declared and alternate normalization; "
              "a separately identified reference-energy interval can also discriminate them.",
    "forces": "stored per-atom property width, raw magnitudes, identity and force arrays vs ASE; units from header",
    "stress": "raw symmetry before ASE packing, independently stored six-vector when available, source declarations",
    "hydrostatic": "src.stress_convention.stress_volume_consistency, log-scale unit discriminator and separate slope-ratio diagnostic",
    "source_units": "ASE readback and plausible magnitudes alone cannot calibrate physical units",
}


def _inspect_file(path, declaration=None, *, data=None, manifest=None):
    """Audit the bytes verified against the declaration or its split manifest."""
    path = Path(path)
    result = {"path": str(path.resolve()), "sha256": None, "status": "unresolved", "frames": [], "groups": [],
              "issues": [], "conversion": {}, "evidence": EVIDENCE, "declaration": None, "declared_fields": {}}
    regressions = []
    try:
        # Keep the byte snapshot used for identity verification and frame inspection identical.
        if data is None:
            data = path.read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        if manifest is not None:
            result["manifest"] = manifest
        if declaration is not None:
            expected = manifest["source_sha256"] if manifest else result["sha256"]
            if declaration["source_sha256"] != expected:
                raise ValueError(f"Declaration source SHA-256 {declaration['source_sha256']} differs from {expected}")
            result["declaration"] = {k: v for k, v in declaration.items() if k != "declared_fields"}
            result["declared_fields"] = declaration["declared_fields"]
        with StringIO(data.decode("utf-8")) as handle:
            for index, (n, header, rows) in enumerate(raw_frames(handle)):
                record, sample = inspect_frame(index, n, header, rows, declared_fields=result["declared_fields"])
                result["frames"].append(record)
                regressions.append(sample)
        if not result["frames"]:
            raise ValueError("no complete frames")
        if manifest is not None and len(result["frames"]) != manifest["count"]:
            raise ValueError(f"Manifest declares {manifest['count']} frames in this split")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result["status"] = "error"
        result["issues"].append(f"File error after {len(result['frames'])} complete frames: {exc}")
    file_summary(result, regressions)
    return result


def audit_file(path, declaration=None, *, data=None, manifest=None):
    entry = _inspect_file(path, declaration, data=data, manifest=manifest)
    return _report([entry], None)["files"][0]


def sources(path):
    if not path.is_dir():
        return [path]
    names = {"train", "valid", "validation", "val", "test"}
    return sorted(p for p in path.iterdir() if p.is_file() and
                  (p.suffix.lower() in (".xyz", ".extxyz") or p.name in names))


def _frame_bytes(data):
    """Keep exact bytes, including line endings, when reconstructing a legacy split."""
    lines = data.splitlines(keepends=True)
    start = 0
    while start < len(lines):
        n = int(lines[start])
        end = start + n + 2
        if n <= 0 or end > len(lines):
            raise ValueError("Invalid frame in split while verifying source SHA-256")
        yield b"".join(lines[start:end])
        start = end


def _archived_members(source_sha256, digests):
    """Some legacy split writers normalized line endings and inter-frame whitespace."""
    provenance_path = Path(__file__).resolve().parents[1] / "reports" / "v072_provenance.json"
    if not provenance_path.is_file():
        return False
    provenance = json.loads(provenance_path.read_bytes())
    members = {name: entry.get("sha256") for name, entry in provenance["split"].items()
               if isinstance(entry, dict)}
    return provenance["dataset"]["sha256"] == source_sha256 and digests == members


def _verified_members(manifest, inputs):
    """Bind the on-disk members to the source named by the manifest."""
    splits = manifest.get("splits")
    paths = {p.stem: p for p in inputs}
    if not isinstance(splits, dict) or not splits or len(paths) != len(inputs) or set(paths) != set(splits):
        raise ValueError("Split files differ from dataset_manifest.json members")
    contents = {name: path.read_bytes() for name, path in paths.items()}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    indices = []
    need_source_hash = False
    for name, split in splits.items():
        if not isinstance(split, dict):
            raise ValueError(f"Invalid manifest split {name}")
        rows = split.get("indices")
        if (not isinstance(rows, list) or type(split.get("count")) is not int or len(rows) != split["count"] or
                any(type(i) is not int for i in rows)):
            raise ValueError(f"Invalid manifest frame count or indices for {name}")
        indices.extend(rows)
        if "sha256" in split:
            if split["sha256"] != digests[name]:
                raise ValueError(f"Split SHA-256 mismatch for {name}: observed {digests[name]}")
        else:
            need_source_hash = True
    if (manifest.get("frames", len(indices)) != len(indices) or
            sorted(indices) != list(range(len(indices)))):
        raise ValueError("Manifest split indices must cover each source frame exactly once")

    if not need_source_hash:
        return contents, "split SHA-256 in dataset_manifest.json"
    if _archived_members(manifest["source_sha256"], digests):
        return contents, "source and split SHA-256 in reports/v072_provenance.json"
    indexed = [None] * len(indices)
    for name, split in splits.items():
        chunks = list(_frame_bytes(contents[name]))
        if len(chunks) != split["count"]:
            raise ValueError(f"Manifest count differs from the frame count in {name}")
        for i, chunk in zip(split["indices"], chunks):
            indexed[i] = chunk
    digest = hashlib.sha256()
    for chunk in indexed:
        digest.update(chunk)
    if digest.hexdigest() != manifest["source_sha256"]:
        raise ValueError(f"Reassembled split source SHA-256 {digest.hexdigest()} differs from manifest "
                         f"{manifest['source_sha256']}")
    return contents, "source SHA-256 from frames reassembled by manifest index"


def _merged_declaration(explicit, automatic):
    if not explicit or not automatic:
        return explicit or automatic
    fields = dict(automatic["declared_fields"])
    conflicts = {}
    for key, value in explicit["declared_fields"].items():
        if key in fields and fields[key] != value:
            conflicts[key] = {"manifest": fields[key], "explicit": value}
        fields[key] = value
    return dict(explicit, declared_fields=fields, conflicting_declarations=conflicts)


def _report(files, frame_details):
    for entry in files:
        rows = entry.pop("frames")
        entry["summary"]["atom_count_histogram"] = dict(Counter(row["atom_count"] for row in rows))
        flags = (row["cell"]["pbc"] for row in rows)
        entry["summary"]["pbc_histogram"] = dict(Counter(
            " ".join("T" if flag else "F" for flag in pbc) if pbc is not None else "unknown" for pbc in flags))
        if frame_details is not None:
            frame_details.append({"path": entry["path"], "sha256": entry["sha256"], "frames": finite_json(rows)})
    statuses = {f["status"] for f in files}
    status = next((s for s in ("error", "unresolved", "declaration_only", "resolved") if s in statuses), "error")
    return finite_json({"status": status, "files": files,
                        "issues": [] if files else ["No train/valid/test split files found"]})


def audit_sources(inputs, declaration=None, *, frame_details=None):
    return _report([_inspect_file(p, declaration) for p in inputs], frame_details)


def audit_path(path, declaration=None, *, frame_details=None):
    path = Path(path)
    try:
        inputs = sources(path)
        explicit = read_declaration(Path(declaration)) if declaration is not None else None
        manifest_path = path / "dataset_manifest.json"
        if not path.is_dir() or not manifest_path.is_file():
            return audit_sources(inputs, explicit, frame_details=frame_details)
        data = manifest_path.read_bytes()
        manifest = json.loads(data)
        if not isinstance(manifest, dict):
            raise ValueError(f"{manifest_path}: expected a JSON object")
        automatic = None
        if "units" in manifest or "declared_fields" in (manifest.get("label_audit") or {}):
            automatic = manifest_declaration(manifest_path, manifest, data)
        if explicit and explicit["source_sha256"] != manifest.get("source_sha256"):
            raise ValueError(f"Declaration source SHA-256 {explicit['source_sha256']} differs from manifest "
                             f"{manifest.get('source_sha256')}")
        effective = _merged_declaration(explicit, automatic)
        if not effective:
            return audit_sources(inputs, frame_details=frame_details)
        contents, membership = _verified_members(manifest, inputs)
        metadata = {"path": str(manifest_path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
                    "source_sha256": manifest["source_sha256"], "membership": membership}
        if automatic:
            metadata.update(id=automatic["id"], declared_fields=automatic["declared_fields"])
        files = [_inspect_file(p, effective, data=contents[p.stem],
                            manifest=dict(metadata, split=p.stem, count=manifest["splits"][p.stem]["count"]))
                 for p in inputs]
        if all(f["status"] != "error" for f in files):
            inherit_source_votes(files)
        return _report(files, frame_details)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        return {"status": "error", "files": [], "issues": [str(exc)]}


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _group_evidence(group):
    def number(key, spec=".5g"):
        value = group.get(key)
        return "unavailable" if value is None else format(value, spec)

    description = (f"{group['composition']} · {group['vote']} · n={group['frames_used']}, "
                   f"volume span/mean={number('volume_span_fraction', '.3%')}, "
                   f"r={number('vote_correlation')}, slope={number('vote_slope')}")
    candidate = group["unit_discriminator"]["candidate"]
    deviation = group["eos_consistency"]["relative_deviation"]
    if candidate is not None:
        description += f" · unit discriminator {candidate}"
    if deviation is not None:
        description += f" · fitted slope deviation from declared scale {deviation:+.2%}"
    if group.get("abstention_reasons"):
        description += " · " + ", ".join(group["abstention_reasons"])
    if group.get("inherited_from"):
        description += f" · inherited from {group['inherited_from']}"
    elif group.get("inherited_claims"):
        description += f" · inherited claims {group['inherited_claims']} carry no vote"
    return description


def _thresholds():
    return (f"Groups vote with n ≥ {MIN_VOTE_FRAMES}, volume span/mean ≥ {MIN_VOLUME_SPAN:.0%}, "
            f"and |r| ≥ {MIN_ABS_CORRELATION:g}. Insufficient groups abstain.")


def _measurements(verdict):
    """Render the numeric evidence carried by the compact report."""
    measurements = []
    for key, value in verdict["measured"].items():
        if isinstance(value, dict) and {"count", "min", "max"} <= value.keys():
            description = f"[{value['min']:.5g}, {value['max']:.5g}], n={value['count']}"
        elif isinstance(value, list) and len(value) > 4:
            description = f"{len(value)} records, first {json.dumps(value[0], ensure_ascii=False)}"
        else:
            description = json.dumps(value, ensure_ascii=False, allow_nan=False)
        measurements.append(f"{key}={description}")
    return ", ".join(measurements)


def markdown(report):
    lines = ["# Label convention audit", "", f"Overall status **{report['status']}**.", "", _thresholds(), ""]
    lines.extend("- " + reason for reason in report["issues"])
    for entry in report["files"]:
        lines.extend(["", f"## {Path(entry['path']).name}", "",
                      f"**{entry['status']}** · {entry['summary']['complete_frames']} complete frames · SHA-256 `{entry['sha256']}`", ""])
        declaration = entry.get("declaration")
        if declaration:
            lines.extend([f"Declaration `{declaration['id']}` · SHA-256 `{declaration['sha256']}`", ""])
        if entry.get("manifest"):
            lines.extend([f"Split membership verified by {entry['manifest']['membership']}.", ""])
        for field, verdict in entry["field_verdicts"].items():
            lines.append(f"- **{field}** · {verdict['status']} · declared `{verdict['declared']}` · "
                         f"measured {_measurements(verdict)}. {verdict['reason']}")
        if entry["groups"]:
            lines.extend(["", "### Composition groups", ""])
            lines.extend("- " + _group_evidence(group) for group in entry["groups"])
        if entry["issues"]:
            lines.extend(["", "### Findings", ""])
            lines.extend("- " + reason for reason in entry["issues"][:8])
            if len(entry["issues"]) > 8:
                lines.append(f"- The JSON report lists all {len(entry['issues'])} findings.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", type=Path, required=True, metavar="OUT")
    parser.add_argument("--frames-out", type=Path, metavar="PATH",
                        help="Also write per-frame diagnostics to this separate JSON file")
    parser.add_argument("--declaration", type=Path, metavar="FILE", help="JSON label declaration bound by source SHA-256")
    args = parser.parse_args(argv)
    out, md = args.json, args.json.with_suffix(".md")
    try:
        report = None
        protected = [args.path]
        if args.declaration is not None:
            protected.append(args.declaration)
        if args.path.is_dir():
            protected.extend([args.path / "dataset_manifest.json",
                              Path(__file__).resolve().parents[1] / "reports" / "v072_provenance.json"])
            try:
                protected.extend(sources(args.path))
            except OSError as exc:
                report = {"status": "error", "files": [], "issues": [str(exc)]}
        destinations = [out, md]
        if args.frames_out is not None:
            destinations.append(args.frames_out)
        for destination in destinations:
            if any(destination.resolve() == p.resolve() or
                   (destination.exists() and p.exists() and destination.samefile(p)) for p in protected):
                raise ValueError("Report destinations must be distinct from each other and all input files")
            protected.append(destination)
        frame_details = [] if args.frames_out is not None else None
        if report is None:
            report = audit_path(args.path, args.declaration, frame_details=frame_details)
        if args.frames_out is not None:
            args.frames_out.parent.mkdir(parents=True, exist_ok=True)
            with args.frames_out.open("w", encoding="utf-8") as stream:
                json.dump({"files": frame_details}, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        md.write_text(markdown(report), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Label audit file error: {exc}", file=sys.stderr)
        return 1
    print(_thresholds())
    for entry in report["files"]:
        if entry["status"] == "error" and entry["issues"]:
            print(f"{Path(entry['path']).name} · {entry['issues'][0]}", file=sys.stderr)
        for group in entry["groups"]:
            print(f"{Path(entry['path']).name} · {_group_evidence(group)}")
    for issue in report["issues"]:
        print(issue, file=sys.stderr)
    print(f"{report['status']}: {out} and {md}")
    return {"resolved": 0, "declaration_only": 0, "unresolved": 2, "error": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
