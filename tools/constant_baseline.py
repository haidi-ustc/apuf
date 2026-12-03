"""Train-only constant baseline errors on explicitly named splits (stage v0.7.3, plan v2 §4).

The baseline is fitted on train only: c = mean over energy-labelled train frames of E/N
(eV/atom). It predicts N*c, zero Cartesian forces and zero stress. Its errors on a split are
the denominators of the normalised metrics:

  energy  per-atom energy MAE, one vote per labelled frame        (eV/atom)
  force   mean |force component|, pooled Cartesian components     (eV/Å)
  stress  mean |stress entry| over all nine entries per frame     (eV/Å³ and GPa)

Definitions and reductions are those of tools/evaluate.py (`fit_baselines`, `errors`,
`metrics`), reused here so the denominators cannot drift from the evaluator.

Split access: train.extxyz is always read, because it is the fit source. A split is
scored only when named with --split; any other file in the directory, test included, is
never opened. When manifest.json lists artifact digests, every file read is checked.
"""
import sys

import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import _sha256
from tools import evaluate as ev

SPLITS = ("train", "valid", "test")
KEYS = {"energy": "energy_per_atom_mae", "force": "force_component_mae", "stress": "stress_nine_mae"}


def _expected_digests(split_dir):
    for name in ("manifest.json", "dataset_manifest.json"):
        path = split_dir / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8")).get("artifact_sha256", {}) or {}
    return {}


def _read(split_dir, split, digests, opened):
    path = split_dir / (split + ".extxyz")
    digest = _sha256(path)
    expected = digests.get(path.name)
    if expected is not None and expected != digest:
        raise ValueError(f"{path} SHA-256 {digest} differs from manifest {expected}")
    opened.append(split)
    return ev.load_split(path), {"path": str(path), "sha256": digest,
                                 "manifest_checked": expected is not None}


def constant_baseline(split_dir, splits):
    split_dir = Path(split_dir)
    unknown = [s for s in splits if s not in SPLITS]
    if unknown or not splits:
        raise ValueError(f"name at least one of {SPLITS} with --split; got {list(splits)}")
    digests = _expected_digests(split_dir)
    opened = []
    train, train_file = _read(split_dir, "train", digests, opened)
    predict, info = ev.fit_baselines(train, None, {}, ("constant",))
    constant = info["constant"]["mean_eV_per_atom"]
    report = {"baseline": "constant", "fit_split": "train", "files": {"train": train_file},
              "constant_eV_per_atom": constant,
              "fit_frames": sum(1 for f in train if f.labels.energy is not None),
              "prediction": "N*c energy, zero forces, zero stress",
              "units": {"energy": "eV/atom", "force": "eV/Å", "stress": "eV/Å³ (also GPa)"},
              "splits": {}}
    for split in dict.fromkeys(splits):
        if split == "train":
            frames = train
        else:
            frames, report["files"][split] = _read(split_dir, split, digests, opened)
        rows = [ev.errors(f, predict("constant", f, None)) for f in frames]
        scores = ev.metrics(rows, "constant")
        entry = {"frames": len(frames)}
        for short, key in KEYS.items():
            entry[short] = scores[key]
        entry["stress_GPa"] = scores["stress_nine_mae_GPa"]
        report["splits"][split] = entry
    report["opened_splits"] = opened
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=SPLITS, required=True,
                        help="split to score (repeatable); unnamed splits are never opened, "
                             "except train, which is always read as the fit source")
    parser.add_argument("--json", type=Path, required=True, help="output JSON artefact")
    args = parser.parse_args(argv)
    try:
        report = constant_baseline(args.split_dir, args.split)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
