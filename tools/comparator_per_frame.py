#!/usr/bin/env python3
"""Per-frame comparator predictions from a saved checkpoint, no retraining (stage s24 I1).

Writes the same CSV columns as `tools/diagnose_v071.py eval-ckpt --per-frame-out`
(rows built by the same `per_frame_rows`), for a MatterSim or CHGNet checkpoint saved
by `benchmarks/compare_mattersim_scratch.py --save-checkpoint` or
`benchmarks/compare_chgnet_scratch.py --save-checkpoint`. Frame id and group come
from the split's manifest.json (and --card), so rows pair with APUF's by frame id.

Run it in the framework's own environment. The test split is read only when named
with --split test.

  python tools/comparator_per_frame.py --framework mattersim --ckpt ms.pt \
      --split-dir S --split valid --per-frame-out ms_valid.csv --json-out ms_valid.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPLITS = ("train", "valid", "test")
GPA = 160.21766208  # GPa per eV/Å³


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _labels(atoms, np):
    return (float(atoms.get_potential_energy()),
            np.asarray(atoms.get_forces(apply_constraint=False), dtype=np.float64),
            np.asarray(atoms.get_stress(voigt=False), dtype=np.float64))


def _pred_dict(atoms, energy_total, force, stress_eva3, np):
    e, f, s = _labels(atoms, np)
    n = len(atoms)
    return {"volume": float(abs(np.linalg.det(np.asarray(atoms.cell.array, dtype=np.float64))))
            if any(atoms.pbc) else None,
            "energy_per_atom": float(energy_total) / n, "force": np.asarray(force, dtype=np.float64),
            "stress": np.asarray(stress_eva3, dtype=np.float64),
            "label_energy_per_atom": e / n, "label_force": f, "label_stress": s, "edges": None}


def predict_mattersim(ckpt_path, frames, device, batch_size):
    import numpy as np
    import torch
    from ase.units import GPa
    from torch_geometric.loader import DataLoader
    from mattersim.datasets.utils.build import build_dataloader
    from mattersim.forcefield.m3gnet.m3gnet import M3Gnet
    from mattersim.forcefield.potential import Potential, batch_to_dict

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ckpt.get("framework") != "mattersim":
        raise ValueError("not a compare_mattersim_scratch.py --save-checkpoint file")
    cfg = ckpt["model_config"]
    model = M3Gnet(device=device, **cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    potential = Potential(model, device=device)
    potential.model.eval()
    labels = [_labels(a, np) for a in frames]
    loader = build_dataloader(frames, [l[0] for l in labels], [l[1] for l in labels],
                              [l[2] / GPa for l in labels], cutoff=cfg["cutoff"],
                              threebody_cutoff=cfg["threebody_cutoff"], batch_size=batch_size,
                              model_type="m3gnet", shuffle=False, only_inference=False)
    graphs = list(loader.dataset)
    if len(graphs) != len(frames):
        raise RuntimeError("MatterSim converter dropped frames; rows would be misaligned")
    preds = []
    k = 0
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        out = potential.forward(batch_to_dict(batch, device=device), include_forces=True,
                                include_stresses=True)
        counts = batch.num_atoms.tolist()
        forces = torch.split(out["forces"].detach().double().cpu(), counts)
        for j, n in enumerate(counts):
            stress = out["stresses"][j].detach().double().cpu().numpy() * GPa  # GPa -> eV/Å³
            preds.append(_pred_dict(frames[k], float(out["total_energy"][j]), forces[j].numpy(), stress, np))
            k += 1
    return preds, {"framework": "mattersim", "model_config": cfg,
                   "mattersim_version": ckpt.get("mattersim_version")}


def predict_chgnet(ckpt_path, frames, device, batch_size):
    import numpy as np
    import torch
    from chgnet.data.dataset import StructureData, collate_graphs
    from chgnet.model.model import CHGNet
    from pymatgen.io.ase import AseAtomsAdaptor
    from torch.utils.data import DataLoader

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CHGNet.from_dict(ckpt["model"]).to(device)
    model.eval()
    adaptor = AseAtomsAdaptor()
    labels = [_labels(a, np) for a in frames]
    data = StructureData(structures=[adaptor.get_structure(a) for a in frames],
                         energies=[l[0] / len(a) for a, l in zip(frames, labels)],
                         forces=[l[1].astype(np.float32) for l in labels],
                         stresses=[(l[2] * GPA).astype(np.float32) for l in labels], shuffle=False)
    preds = []
    k = 0
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=collate_graphs)
    for graphs, _ in loader:
        graphs = [g.to(device) for g in graphs]
        out = model(graphs, task="efs")
        for j, graph in enumerate(graphs):
            n = len(frames[k])
            energy_total = float(out["e"][j]) * n          # CHGNet energy is per atom
            stress = out["s"][j].detach().double().cpu().numpy() / GPA   # GPa -> eV/Å³
            preds.append(_pred_dict(frames[k], energy_total, out["f"][j].detach().double().cpu().numpy(),
                                    stress, np))
            k += 1
    return preds, {"framework": "chgnet"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--framework", choices=["mattersim", "chgnet"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--split", action="append", choices=SPLITS, required=True,
                    help="repeatable; test is read only when named here")
    ap.add_argument("--card", default=None, help="dataset card JSON for the 'group' column")
    ap.add_argument("--per-frame-out", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    from ase.io import read
    from tools.per_frame_schema import frame_identity
    from tools.provenance import run_provenance
    diagnose = _load_module("diagnose_v071_cmp", ROOT / "tools" / "diagnose_v071.py")
    predict = predict_mattersim if args.framework == "mattersim" else predict_chgnet
    rows = []
    report = {"command": "comparator-per-frame", "framework": args.framework,
              "ckpt": {"path": str(Path(args.ckpt).resolve()),
                       "sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()},
              "groups": {}}
    for split in dict.fromkeys(args.split):
        frames = read(str(Path(args.split_dir) / f"{split}.extxyz"), index=":", format="extxyz")
        preds, info = predict(args.ckpt, frames, args.device, args.batch_size)
        report["model"] = info
        ids = frame_identity(args.split_dir, split, len(frames), args.card)
        rows.extend(diagnose.per_frame_rows(split, 0, {"skin": "", "builder": ""}, preds, ids,
                                            model=args.framework))
        report["groups"][split] = {"frames": len(frames), "metrics": [diagnose._aggregate(preds)]}
    diagnose.write_per_frame(args.per_frame_out, rows)
    report["per_frame_out"] = {"path": str(args.per_frame_out), "rows": len(rows),
                               "columns": list(diagnose.PER_FRAME_COLUMNS)}
    report["provenance"] = run_provenance(device=args.device, argv=argv)
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
