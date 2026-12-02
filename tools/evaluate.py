"""Score frozen APUF checkpoints and train-only baselines on explicit held-out splits."""
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import _sha256
from tools.audit_labels import columns, first_key, FORCE_KEYS, GPA, header_fields, raw_frames, STRESS_KEYS
from tools.build_splits import design_for
from tools.dataset_card import cell_and_pbc, fingerprints, RADIAL_BINS, RADIAL_WIDTH

BASELINES = ("constant", "composition_linear", "radial")
RIDGE = 1e-6
AXES = {"atom_count": "atoms/frame", "volume": "Å³/frame", "density": "atoms/Å³",
        "coordination": "neighbours/atom", "temperature": "K",
        "distance_to_train": "neighbours/atom per shell and species pair"}


@dataclass
class Labels:
    energy: Optional[float]
    forces: Optional[np.ndarray]
    stress: Optional[np.ndarray]


@dataclass
class Frame:
    atoms: Atoms
    labels: Labels
    counts: Counter
    formula: str
    temperature: Optional[float]


def read_frame(n, comment, rows):
    header = header_fields(comment)
    arrays = columns(header.get("Properties", "species:S:1:pos:R:3"), rows)
    cell, pbc = cell_and_pbc(header)
    # Extxyz defaults to periodic with Lattice, nonperiodic otherwise.
    pbc = pbc or ("TTT" if cell is not None else "FFF")
    species = arrays[first_key(arrays, ("species", "element", "Z", "numbers"))]
    positions = arrays[first_key(arrays, ("pos", "positions"))]
    atoms = Atoms(species.tolist(), positions=positions, cell=cell, pbc=[v == "T" for v in pbc])
    key = first_key(header, ("energy", "total_energy", "REF_energy", "energy_per_atom", "free_energy"))
    energy = float(header[key]) if key else None
    if key == "energy_per_atom":
        energy *= n
    forces = arrays.get(first_key(arrays, FORCE_KEYS))
    if forces is not None and forces.shape != (n, 3):
        raise ValueError("expected three Cartesian force components per atom")
    stress = None
    key = first_key(header, (k for k in STRESS_KEYS if k != "virial"))
    if key:
        values = np.asarray(header[key].split(), dtype=float)
        stress = voigt_6_to_full_3x3_stress(values) if values.size == 6 else values.reshape(3, 3)
        if not np.allclose(stress, stress.T, rtol=0, atol=1e-10):
            raise ValueError("stress labels must be symmetric")
    key = first_key(header, ("temperature_K", "temperature"))
    temperature = float(header[key]) if key else None
    if any(not np.isfinite(x).all() for x in (energy, forces, stress, positions, temperature)
           if x is not None):
        raise ValueError("nonfinite coordinate or label")
    return Frame(atoms, Labels(energy, forces, stress), Counter(atoms.get_chemical_symbols()),
                 atoms.get_chemical_formula(), temperature)


def load_split(path):
    frames = []
    with path.open(encoding="utf-8") as stream:
        for index, parts in enumerate(raw_frames(stream)):
            try:
                frames.append(read_frame(*parts))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}, frame {index}: {exc}") from exc
    if not frames:
        raise ValueError(f"empty split: {path}")
    return frames


def reference_for(splits, manifest):
    train = splits["train"]
    elements = sorted({el for frame in train for el in frame.counts})
    labelled = [f for f in train if f.labels.energy is not None]
    design = design_for([f.counts for f in labelled], elements).reshape(-1, len(elements))
    entry = manifest.get("elemental_reference")
    if entry is not None:
        if entry.get("basis") != "train_only" or entry.get("units") != "eV/atom":
            raise ValueError("expected train_only elemental reference in eV/atom")
        values = entry["values"]
        source = "manifest elemental_reference"
    else:
        coeff = np.linalg.lstsq(design, [f.labels.energy for f in labelled], rcond=None)[0]
        values = dict(zip(elements, coeff.tolist()))
        source = "least squares on labelled train frames"
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite elemental reference")
    # Unique reference energies are possible even when element coefficients are nonunique.
    support = np.unique(design, axis=0)
    rank = np.linalg.matrix_rank(support) if len(support) else 0
    for name in ("valid", "test"):
        checked = set()
        for index, f in enumerate(splits[name]):
            if f.formula in checked:
                continue
            row = design_for([f.counts], elements)
            if (set(f.counts) - set(values) or set(f.counts) - set(elements)
                    or np.linalg.matrix_rank(np.vstack([support, row])) > rank):
                raise ValueError(f"{name} frame {index}: composition {f.formula} is not covered by train reference")
            checked.add(f.formula)
    if set(elements) - set(values):
        raise ValueError(f"reference lacks training elements {sorted(set(elements) - set(values))}")
    return elements, values, source


def radial_vector(frame, pairs):
    atoms = frame.atoms
    # Card channel indices follow lexicographic chemical symbols.
    symbols = np.asarray(atoms.get_chemical_symbols())
    order = np.argsort(symbols, kind="stable")
    local = sorted(frame.counts)
    _, radial = fingerprints(tuple(symbols[order]), atoms.positions[order],
                             atoms.cell.array if atoms.cell.any() else None,
                             "".join("T" if p else "F" for p in atoms.pbc))
    blocks = radial.reshape(len(local), len(local), RADIAL_BINS)
    result = np.zeros((len(pairs), RADIAL_BINS))
    for k, (a, b) in enumerate(pairs):
        if a in frame.counts and b in frame.counts:
            result[k] = blocks[local.index(a), local.index(b)]
    return result.ravel()


def ref_energy(frame, reference):
    return sum(n * reference[el] for el, n in frame.counts.items())


def fit_baselines(train, features, reference, names):
    idx = [i for i, f in enumerate(train) if f.labels.energy is not None]
    constant = np.mean([train[i].labels.energy / len(train[i].atoms) for i in idx])
    info = {"constant": {"mean_eV_per_atom": float(constant), "denominator": "labelled train frames"},
            "composition_linear": {"coefficients_eV_per_atom": reference}}
    weights = None
    if "radial" in names:
        x = features[idx]
        y = [(train[i].labels.energy - ref_energy(train[i], reference)) / len(train[i].atoms) for i in idx]
        weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y)
        info["radial"] = {"target": "energy only", "features": "radial fingerprint; elemental reference offset",
                         "ridge": RIDGE, "loss": "sum over labelled train frames of squared eV/atom residual"}
    def predict(name, frame, feature):
        n = len(frame.atoms)
        if name == "radial":
            return Labels(ref_energy(frame, reference) + n * (feature @ weights), None, None)
        energy = constant * n if name == "constant" else ref_energy(frame, reference)
        return Labels(energy, np.zeros((n, 3)), np.zeros((3, 3)))
    return predict, info


def load_predictor(path, requested):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from src.apuf_invariant import energy_force_stress, model_from_config
    from src.neighbors import build_neighbor_graph, precision_safe_skin
    from train_apuf import load_checkpoint

    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = load_checkpoint(path, device)
    model = model_from_config(saved["config"]).to(device=device, dtype=torch.float32)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()

    def predict(frame):
        a = frame.atoms
        skin, _ = precision_safe_skin(a.positions, a.cell.array, a.pbc, model.cutoff, 0.5)
        edges, shifts = build_neighbor_graph(a, model.cutoff, skin, "ase")
        def floating(array):
            return torch.as_tensor(array, dtype=torch.float32, device=device)
        with torch.enable_grad():
            energy, force, stress = energy_force_stress(
                model, torch.as_tensor(a.numbers, device=device), floating(a.positions),
                floating(a.cell.array), create_graph=False, pbc=tuple(a.pbc),
                compute_stress=frame.labels.stress is not None and abs(a.cell.volume) > 1e-12,
                edge_index=edges.to(device), edge_shifts=floating(shifts))
        return Labels(float(energy.detach()), force.detach().cpu().numpy(),
                      None if stress is None else stress.detach().cpu().numpy())

    return predict, {"path": str(path), "sha256": _sha256(path), "device": device,
                     "dtype": "float32", "tf32": False, "deterministic_algorithms": True, "neighbor_builder": "ase",
                     "requested_skin_A": 0.5, "cutoff_A": model.cutoff}


@dataclass
class Errors:
    n: int
    energy: Optional[float]
    forces: Optional[np.ndarray]
    stress: Optional[np.ndarray]


def errors(frame, prediction):
    def difference(label, pred):
        if pred is None or label is None:
            return None
        if not np.isfinite(pred).all():
            raise ValueError(f"nonfinite prediction for {frame.formula}")
        return np.asarray(pred, dtype=float) - label
    lab = frame.labels
    return Errors(len(frame.atoms), difference(lab.energy, prediction.energy),
                  difference(lab.forces, prediction.forces), difference(lab.stress, prediction.stress))


def measurement(value, unit, denominator, count, reason=None):
    item = dict(value=value, unit=unit, denominator=denominator, count=int(count))
    if value is None:
        item["reason"] = reason
    return item


def metrics(rows, model=None):
    """Pool signed errors, retaining frame votes for energy and atom votes for forces."""
    scores = {}
    def reduce(key, data, unit, denominator, statistics=("mae", "rmse")):
        values = np.asarray(data, dtype=float)
        if values.size:
            if statistics == ("mae", "rmse"):
                results = [np.mean(np.abs(values)), np.sqrt(np.mean(np.square(values)))]
            else:
                results = [np.mean(values), *np.percentile(values, [50, 90])]
        else:
            results = [None] * len(statistics)
        for stat, result in zip(statistics, results):
            reason = ("radial predicts energy only" if model == "radial" and not key.startswith("energy")
                      else "no paired labels and predictions for this group")
            name = key + "_" + stat
            scores[name] = measurement(result, unit, denominator, values.size, reason)
            if unit == "eV/Å³":
                gpa = None if result is None else result * GPA
                scores[name + "_GPa"] = measurement(gpa, "GPa", denominator, values.size, reason)

    reduce("energy", [r.energy for r in rows if r.energy is not None], "eV", "frames")
    reduce("energy_per_atom", [r.energy / r.n for r in rows if r.energy is not None], "eV/atom", "frames")
    forces = [r.forces for r in rows if r.forces is not None]
    f = np.concatenate(forces) if forces else np.empty((0, 3))
    reduce("force_component", f, "eV/Å", "Cartesian components")
    reduce("force_norm", np.linalg.norm(f, axis=1), "eV/Å", "atoms", ("mean", "median", "p90"))
    tensors = np.array([r.stress for r in rows if r.stress is not None]).reshape(-1, 3, 3)
    h = tensors.trace(axis1=1, axis2=2) / 3
    reduce("hydrostatic", h, "eV/Å³", "frames")
    i, j = np.triu_indices(3)
    for name, tensor in [("stress", tensors), ("deviatoric", tensors - h[:, None, None] * np.eye(3))]:
        reduce(name + "_six", tensor[:, i, j], "eV/Å³", "independent tensor components")
        reduce(name + "_nine", tensor, "eV/Å³", "tensor entries")
    return scores


def ratios(model, baseline):
    result = {}
    for key, m in model.items():
        b = baseline[key]
        reason = None
        if m["value"] is None:
            reason = m["reason"]
        elif b["value"] is None:
            reason = "baseline: " + b["reason"]
        elif b["count"] != m["count"]:
            reason = "model and baseline scored different samples"
        elif b["value"] == 0:
            reason = "zero baseline error"
        value = m["value"] / b["value"] if reason is None else None
        result[key] = measurement(value, "1", m["denominator"], m["count"], reason)
    return result


def group_scores(frames, residuals, indices, names, comparators, element=None):
    scores = {}
    for name, all_rows in residuals.items():
        rows = [all_rows[i] for i in indices]
        if element is not None:
            # E and stress belong to the whole frame. Restrict only the force rows.
            rows = [Errors(r.n, r.energy, None if r.forces is None else
                           r.forces[np.asarray(frames[i].atoms.get_chemical_symbols()) == element], r.stress)
                    for i, r in zip(indices, rows)]
        scores[name] = metrics(rows, name)
    return {name: {"metrics": scores[name],
                   "relative_to": {b: ratios(scores[name], scores[b]) for b in comparators}}
            for name in names}


def properties(frames, features, train_features):
    result = {key: [] for key in AXES}
    for f, vector in zip(frames, features):
        n = len(f.atoms)
        volume = f.atoms.cell.volume or None
        values = dict(atom_count=n, volume=volume, density=n / volume if volume else None,
                      coordination=float(vector.sum()), temperature=f.temperature,
                      distance_to_train=float(np.abs(train_features - vector).max(axis=1).min()))
        for key in result:
            result[key].append(values[key])
    return result


def property_bins(key, values, score):
    available = [i for i, v in enumerate(values) if v is not None]
    missing = len(values) - len(available)
    bins = []
    if available:
        x = np.asarray([values[i] for i in available])
        cuts = np.unique(x)[:-1] if key == "atom_count" else np.unique(np.percentile(x, [25, 50, 75]))
        groups = np.searchsorted(cuts, x, side="left")
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            bins.append(dict(min=float(x[members].min()), max=float(x[members].max()),
                             frames=len(members), models=score([available[j] for j in members])))
    reasons = {"temperature": "no temperature in frame header",
               "density": "no positive cell volume", "volume": "no positive cell volume"}
    return dict(unit=AXES[key], denominator="frames", missing_frames=missing,
                missing_reason=reasons.get(key) if missing else None, bins=bins or None)


def evaluate_split(frames, features, train_features, predictions, names, comparators):
    residuals = {name: [errors(f, p) for f, p in zip(frames, preds)] for name, preds in predictions.items()}

    def score(indices, element=None):
        return group_scores(frames, residuals, indices, names, comparators, element)

    elements = sorted({el for frame in frames for el in frame.counts})
    formulas = sorted({f.formula for f in frames})
    axes = properties(frames, features, train_features)
    return dict(frames=len(frames), overall=score(range(len(frames))),
                by_element={el: score([i for i, f in enumerate(frames) if el in f.counts], el)
                            for el in elements},
                by_composition={c: score([i for i, f in enumerate(frames) if f.formula == c])
                                for c in formulas},
                by_property={key: property_bins(key, vals, score) for key, vals in axes.items()})


def evaluate_directory(directory, checkpoint, baselines, device, seeds):
    names = list(dict.fromkeys(baselines or ([] if checkpoint else BASELINES)))
    if checkpoint:
        names.append("checkpoint")
    comparators = list(dict.fromkeys(["constant", "composition_linear", *[n for n in names if n in BASELINES]]))
    paths = {s: directory / (s + ".extxyz") for s in ("train", "valid", "test")}
    hashes = {s: _sha256(path) for s, path in paths.items()}
    manifest = {}
    for filename in ("manifest.json", "dataset_manifest.json"):
        path = directory / filename
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            for s, file in paths.items():
                expected = manifest.get("artifact_sha256", {}).get(file.name)
                if expected is not None and expected != hashes[s]:
                    raise ValueError(f"{file}: SHA-256 disagrees with {filename}")
            break
    splits = {s: load_split(path) for s, path in paths.items()}
    elements, reference, source = reference_for(splits, manifest)
    pairs = list(combinations_with_replacement(elements, 2))
    features = {s: np.stack([radial_vector(f, pairs) for f in frames]) for s, frames in splits.items()}
    fit, info = fit_baselines(splits["train"], features["train"], reference, comparators)
    if checkpoint:
        predict_checkpoint, info["checkpoint"] = load_predictor(checkpoint, device)
    report = dict(split_dir=str(directory), split_sha256=hashes,
                  reference=dict(source=source, values=reference, unit="eV/atom", basis="train_only"),
                  models={name: info[name] for name in dict.fromkeys(names + comparators)},
                  fingerprint=dict(method="dataset_card directed radial neighbours per atom by unordered species pair",
                                   pairs=pairs, bins_per_pair=RADIAL_BINS, bin_width_A=RADIAL_WIDTH,
                                   distance="minimum over train frames of maximum absolute feature difference"),
                  seed_summary=dict(requested=seeds or [], independent_runs=1,
                                    mean_field="metrics.<metric>.value", std=None,
                                    reason="All baselines are deterministic. A frozen checkpoint supplies one weight set; "
                                           "repeating evaluation seeds gives no independent fits."),
                  splits={})
    # Identical training fingerprints give exactly the same nearest-neighbour distance.
    train_features = np.unique(features["train"], axis=0)
    for s in ("valid", "test"):
        frames = splits[s]
        preds = {b: [fit(b, f, x) for f, x in zip(frames, features[s])] for b in comparators}
        if checkpoint:
            preds["checkpoint"] = [predict_checkpoint(f) for f in frames]
        report["splits"][s] = evaluate_split(frames, features[s], train_features, preds, names, comparators)
    return report


def markdown(report):
    lines = ["# Evaluation", "", f"Split directory `{report['split_dir']}`.",
             "", report["seed_summary"]["reason"], "",
             "Ratios divide each error by the named baseline on the same samples.", ""]
    lines.extend(["The constant predicts the equal-frame training mean energy per atom. "
                  "Composition linear predicts total energy from train elemental coefficients. "
                  "Both predict zero forces and stress.", "",
                  "Distance to train is the nearest training fingerprint in the maximum-component norm. "
                  "The fingerprint counts directed neighbours per atom by species pair in 16 shells of 0.25 Å.", ""])
    if "radial" in report["models"]:
        lines.extend([f"Radial fits the residual energy per atom on that fingerprint with ridge {RIDGE:g}. "
                      "It predicts energy only.", ""])

    def render(item):
        return f"{item['value']:.8g}" if item['value'] is not None else "null (" + item['reason'] + ")"

    def table(title, models):
        lines.extend(["### " + title, ""])
        for name, group in models.items():
            comparisons = group["relative_to"]
            lines.extend([f"**{name}**", "", "| Metric | Value | Unit | Denominator | Count | " +
                          " | ".join("Ratio to " + b for b in comparisons) + " |",
                          "|" + "---|" * (5 + len(comparisons))])
            for key, m in group["metrics"].items():
                row = [key, render(m), m["unit"], m["denominator"], str(m["count"])]
                row.extend(render(scores[key]) for scores in comparisons.values())
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    for name, split in report["splits"].items():
        lines.extend(["## " + name, ""])
        table("Overall", split["overall"])
        for dimension in ("by_element", "by_composition"):
            for value, group in split[dimension].items():
                table(f"{dimension} · {value}", group)
        for axis, prop in split["by_property"].items():
            for b in prop["bins"] or []:
                table(f"{axis} · {b['min']:.8g} to {b['max']:.8g} {prop['unit']} ({b['frames']} frames)",
                      b["models"])
            if prop["missing_frames"]:
                lines.extend([f"{axis} is null for {prop['missing_frames']} frames ({prop['missing_reason']}).", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=BASELINES, action="append",
                        help="report this baseline (repeatable); without a model selection report all three")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--md", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", action="append", type=int, help="requested evaluation seed (repeatable)")
    args = parser.parse_args(argv)
    if args.md and args.md.resolve() == args.json.resolve():
        parser.error("--json and --md require different files")
    report = evaluate_directory(args.split_dir, args.checkpoint, args.baseline, args.device, args.seed)
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    args.json.write_text(output + "\n", encoding="utf-8")
    if args.md:
        args.md.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
