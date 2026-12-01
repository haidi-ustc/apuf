"""Evaluate the frozen v0.7.2 protocol on explicit, pre-existing split files."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.apuf_invariant import model_from_config
from src.data_pipeline import load_ase_atoms
from train_apuf import GPA_PER_EV_A3, evaluate, file_identity, git_identity, load_checkpoint, make_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--json", type=Path, default=Path("reports/reproduction_metrics.json"))
    args = parser.parse_args()
    paths = {name: args.split_dir / (name + ".extxyz") for name in ("train", "valid", "test")}
    for path in [args.checkpoint, *paths.values()]:
        if not path.is_file():
            parser.error("missing required file: {}".format(path))
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = load_checkpoint(args.checkpoint, device)
    model = model_from_config(saved["config"]).to(device=device, dtype=torch.float32)
    model.load_state_dict(saved["state_dict"], strict=True)
    report = {
        "checkpoint": file_identity(args.checkpoint),
        "code_version": saved["code_version"], "best_epoch": saved["best_epoch"],
        "evaluation": {"cutoff_A": model.cutoff, "requested_neighbor_backend": "sparse",
                       "requested_neighbor_builder": "ase", "requested_skin_A": 0.5, "dtype": "float32",
                       "tf32": False, "device": name, "torch": str(torch.__version__),
                       "python": sys.version.split()[0], "cuda_build": torch.version.cuda,
                       "gpu": torch.cuda.get_device_name(device) if name == "cuda" else None,
                       "git": git_identity(Path(__file__).resolve().parents[1])},
        "definitions": {
            "energy": "Mean over frames of absolute total-energy error divided by frame atom count.",
            "force": "Sum of absolute Cartesian force errors divided by three times the total atoms.",
            "stress": "Mean absolute error over xx, yy, zz, yz, xz, xy of each labelled frame.",
            "archived_stress": "Mean absolute error over all nine tensor entries of each labelled frame.",
            "GPa_per_eV_A3": GPA_PER_EV_A3,
            "constant": "Equal-frame mean of training E/N, scored as mean absolute error in E/N.",
            "eval_mean_diagnostic": "Same score using the evaluated split's own equal-frame mean of E/N.",
        },
        "splits": {},
    }
    manifest = args.split_dir / "dataset_manifest.json"
    if manifest.is_file():
        report["split_manifest"] = file_identity(manifest)
    for split, path in paths.items():
        structures, loader = load_ase_atoms(path)
        if not structures:
            raise ValueError("empty split: {}".format(path))
        energies = [float(a.get_potential_energy()) / len(a) for a in structures]
        split_mean = math.fsum(energies) / len(energies)
        if split == "train":
            train_mean = split_mean
        cache = make_cache(structures, device, model.cutoff, neighbor_backend="sparse",
                           neighbor_skin=0.5, neighbor_builder="ase")
        if any(item["stress"] is None or not any(item["pbc"]) for item in cache):
            raise ValueError("frozen protocol requires periodic frames with stress labels: {}".format(path))
        metrics = evaluate(model, cache, device, include_symmetric_stress=True)
        del cache
        metrics["archived_stress_mae_eV_A3"] = metrics.pop("stress_mae_eV_A3")
        metrics["archived_stress_mae_GPa"] = metrics.pop("stress_mae_GPa")
        metrics["stress_mae_eV_A3"] = metrics.pop("stress_mae_six_eV_A3")
        metrics["stress_mae_GPa"] = metrics["stress_mae_eV_A3"] * GPA_PER_EV_A3
        report["splits"][split] = {
            **file_identity(path), "loader": loader, "frames": len(energies),
            "atom_counts": sorted({len(a) for a in structures}), **metrics,
            "constant_predictor_energy_mae_eV_atom":
                math.fsum(abs(e - train_mean) for e in energies) / len(energies),
            "eval_mean_diagnostic_mae_eV_atom":
                math.fsum(abs(e - split_mean) for e in energies) / len(energies),
            "mean_label_eV_atom": split_mean,
        }
    report["constant_prediction_eV_atom"] = train_mean
    output = json.dumps(report, indent=2, allow_nan=False)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
