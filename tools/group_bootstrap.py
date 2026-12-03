"""Confidence intervals for E/F/S MAEs by resampling whole structural groups (plan v2 §5).

Resampling unit: the split builder's own unit. The split directory's manifest.json names
the dataset card (by SHA-256), the grouping field (`split_field`) and the frame
assignment. Units are rebuilt with tools/build_splits.check_card and whole_units, i.e.
the groups of that field merged through the card's exact, near and cross-size duplicate
links. No grouping is invented here; a card whose digest differs from the manifest is
refused.

Input: per-frame CSVs from `tools/diagnose_v071.py eval-ckpt --per-frame-out`, one per
model (LABEL=PATH, repeatable). Every frame of the chosen split must be present exactly
once for the chosen graph config, so a subset can never be bootstrapped silently.

Statistics per resample (ratio of sums over the resampled frames, the same pooling as
the evaluator): energy MAE per atom (frame votes), force-component MAE (component votes),
nine-entry stress MAE (entry votes). All models share the same resampled units, so
differences against --reference are paired. --mean NAME=A,B,C adds the per-resample mean
of several labels (e.g. seeds of one configuration). With --constant-json (from
tools/constant_baseline.py) the normalised ratios model/constant are resampled too.
"""
import sys

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_splits import check_card, whole_units

SPLITS = ("train", "valid", "test")
METRICS = ("energy", "force", "stress")
UNITS = {"energy": "eV/atom", "force": "eV/Å", "stress": "eV/Å³ (nine entries)"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_units(split_dir, card_path, split):
    """Unit id (0..U-1, first-appearance order) for each frame of the split file."""
    manifest = json.loads((Path(split_dir) / "manifest.json").read_text(encoding="utf-8"))
    card_digest = sha256(card_path)
    if manifest.get("card_sha256") != card_digest:
        raise ValueError(f"card SHA-256 {card_digest} differs from manifest {manifest.get('card_sha256')}")
    field = manifest["split_field"]
    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    groups, dup = check_card(card, manifest["structure_count"], field)
    unit_of = {}
    for unit, members in enumerate(whole_units(groups, dup)):
        for i in members:
            unit_of[i] = unit
    indices = manifest["assignment"][split]
    dense = {}
    frame_units = [dense.setdefault(unit_of[i], len(dense)) for i in indices]
    info = {"manifest_sha256": sha256(Path(split_dir) / "manifest.json"), "card_sha256": card_digest,
            "split_field": field, "unit_rule": "build_splits.whole_units(card grouping[split_field], duplicates)",
            "regime": manifest.get("regime")}
    return np.asarray(frame_units, dtype=np.int64), len(dense), info


def read_frames(path, split, config, n_frames):
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split or int(row["config"]) != config:
                continue
            index = int(row["index"])
            if index in rows:
                raise ValueError(f"{path}: frame {index} appears twice for split {split}, config {config}")
            rows[index] = row
    if sorted(rows) != list(range(n_frames)):
        raise ValueError(f"{path}: has {len(rows)} rows for split {split}, config {config}; "
                         f"the split has {n_frames} frames and every one is required")
    ordered = [rows[i] for i in range(n_frames)]

    def column(name, empty=0.0):
        return np.array([float(r[name]) if r[name] != "" else empty for r in ordered])

    fc = column("force_components"); sc = column("stress_components")
    return {"energy_abs": np.abs(column("energy_residual_eV_atom")), "energy_votes": np.ones(n_frames),
            "label_energy": column("label_energy_per_atom_eV"),
            "force_sum": column("force_mae_eV_A") * fc, "force_votes": fc,
            "force_label_sum": column("force_label_abs_mean_eV_A") * fc,
            "stress_sum": column("stress_mae_eV_A3") * sc, "stress_votes": sc,
            "stress_label_sum": column("stress_label_abs_mean_eV_A3") * sc}


def unit_sums(frames, frame_units, n_units, constant):
    def per_unit(values):
        return np.bincount(frame_units, weights=values, minlength=n_units)
    sums = {key: per_unit(frames[key]) for key in ("energy_abs", "energy_votes", "force_sum",
                                                   "force_votes", "stress_sum", "stress_votes")}
    if constant is not None:
        sums["energy_base"] = per_unit(np.abs(frames["label_energy"] - constant))
        sums["force_base"] = per_unit(frames["force_label_sum"])
        sums["stress_base"] = per_unit(frames["stress_label_sum"])
    return sums


def statistics(sums, weights):
    """weights: (R, U) unit multiplicities. Returns metric -> (R,) arrays."""
    def ratio(num, den):
        n = weights @ sums[num]; d = weights @ sums[den]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)
    out = {"energy": ratio("energy_abs", "energy_votes"), "force": ratio("force_sum", "force_votes"),
           "stress": ratio("stress_sum", "stress_votes")}
    if "energy_base" in sums:
        out["energy_ratio"] = ratio("energy_abs", "energy_base")
        out["force_ratio"] = ratio("force_sum", "force_base")
        out["stress_ratio"] = ratio("stress_sum", "stress_base")
    return out


def interval(values, confidence):
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    lo, hi = np.percentile(values, [50 * (1 - confidence), 50 * (1 + confidence)])
    return {"low": float(lo), "high": float(hi), "sd": float(values.std(ddof=1)) if values.size > 1 else None}


def bootstrap(split_dir, card, split, per_frame, means, reference, resamples, seed, confidence,
              config=0, constant_json=None):
    if split not in SPLITS:
        raise ValueError(f"--split must be one of {SPLITS}")
    frame_units, n_units, info = split_units(split_dir, card, split)
    constant = None
    if constant_json:
        constant = json.loads(Path(constant_json).read_text(encoding="utf-8"))["constant_eV_per_atom"]
    labels = list(per_frame)
    sums = {label: unit_sums(read_frames(path, split, config, len(frame_units)), frame_units, n_units, constant)
            for label, path in per_frame.items()}
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=resamples).astype(float)
    full = np.ones((1, n_units))
    point = {label: {k: float(v[0]) for k, v in statistics(s, full).items()} for label, s in sums.items()}
    draws = {label: statistics(s, weights) for label, s in sums.items()}
    for name, members in means.items():
        missing = [m for m in members if m not in sums]
        if missing:
            raise ValueError(f"--mean {name}: unknown labels {missing}")
        keys = draws[members[0]].keys()
        draws[name] = {k: np.mean([draws[m][k] for m in members], axis=0) for k in keys}
        point[name] = {k: float(np.mean([point[m][k] for m in members])) for k in keys}
        labels.append(name)
    reference = reference or labels[0]
    if reference not in draws:
        raise ValueError(f"--reference {reference} is not a label")
    report = {"split": split, "config": config, "frames": int(len(frame_units)), "units": int(n_units),
              "resamples": resamples, "seed": seed, "confidence": confidence,
              "resampling": "units drawn with replacement, multinomial(U, 1/U) per resample", **info,
              "metric_units": {**UNITS, "*_ratio": "dimensionless, model / train-constant baseline"},
              "constant_eV_per_atom": constant,
              "inputs": {label: {"path": str(path), "sha256": sha256(path)} for label, path in per_frame.items()},
              "means": means, "reference": reference, "models": {}, "paired_differences": {}}
    for label in labels:
        report["models"][label] = {k: {"value": point[label][k], **(interval(v, confidence) or {})}
                                   for k, v in draws[label].items()}
    for label in labels:
        if label == reference:
            continue
        report["paired_differences"][f"{label} - {reference}"] = {
            k: {"value": point[label][k] - point[reference][k],
                **(interval(draws[label][k] - draws[reference][k], confidence) or {})}
            for k in draws[label]}
    return report


def _pairs(values, flag):
    out = {}
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"{flag} expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        if name in out:
            raise ValueError(f"{flag}: duplicate name {name}")
        out[name] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", type=Path, required=True, help="split directory with manifest.json")
    parser.add_argument("--card", type=Path, required=True, help="dataset card named by the manifest's card_sha256")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--per-frame", action="append", required=True, metavar="LABEL=CSV",
                        help="eval-ckpt --per-frame-out file (repeatable)")
    parser.add_argument("--mean", action="append", metavar="NAME=A,B,...",
                        help="per-resample mean of several labels, e.g. seeds of one configuration")
    parser.add_argument("--reference", default=None, help="label for paired differences (default: first)")
    parser.add_argument("--config", type=int, default=0, help="graph config index in the CSV")
    parser.add_argument("--constant-json", type=Path, default=None,
                        help="tools/constant_baseline.py output, to resample normalised ratios")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        per_frame = {k: Path(v) for k, v in _pairs(args.per_frame, "--per-frame").items()}
        means = {k: v.split(",") for k, v in _pairs(args.mean, "--mean").items()}
        if args.resamples < 1 or not 0 < args.confidence < 1:
            raise ValueError("--resamples must be >= 1 and 0 < --confidence < 1")
        report = bootstrap(args.split_dir, args.card, args.split, per_frame, means, args.reference,
                           args.resamples, args.seed, args.confidence, args.config, args.constant_json)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
