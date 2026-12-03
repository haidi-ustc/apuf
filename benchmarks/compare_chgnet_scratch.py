#!/usr/bin/env python3
"""CHGNet from-scratch comparison on the same APUF/MatterSim split and budget.

Uses CHGNet's native Trainer with MSE and common coefficients E=1, F=1,
S=0.1 in GPa units. AtomRef is fitted on the training split only. A cycle
sampler reproduces the APUF/MatterSim training-index sequence.

Usage:
  compare_chgnet_scratch.py --train t.extxyz --valid v.extxyz --test te.extxyz \
      --structures 10000 --batch-size 8 --epochs 1 --seed 42 --device cuda --out out.json
"""
import argparse, json, random, sys, tempfile, time, math, os, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ase.io import read

from chgnet.data.dataset import StructureData, collate_graphs
from chgnet.model.composition_model import AtomRef
from chgnet.model.model import CHGNet
from chgnet.trainer import Trainer
from torch.utils.data import DataLoader, Sampler

from train_apuf import CoverageShuffle
from tools.provenance import run_provenance

GPA = 160.21766208  # eV/A^3 per GPa


class EpochCoverageSampler(Sampler):
    """Same deterministic no-replacement cycle sampler used by APUF/MatterSim."""
    def __init__(self, n, steps, seed):
        self.n=n
        self.coverage = CoverageShuffle(n, seed)
        self.steps = min(n, steps) if steps else n
        self.seed=seed
        self.epoch=0
        self.epoch_indices = []

    def __iter__(self):
        self.epoch+=1
        if self.steps==self.n:
            indices=list(range(self.n))
            random.Random(self.seed+self.epoch).shuffle(indices)
        else:
            indices=self.coverage.take(self.steps)
        self.epoch_indices.append(list(indices))
        return iter(indices)

    def __len__(self):
        return self.steps


def load(path):
    frames = read(path, index=":")
    structures, energies, forces, stresses = [], [], [], []
    for a in frames:
        e = a.get_potential_energy()
        f = a.get_forces()
        s = a.get_stress(voigt=False)  # eV/A^3, ASE convention (tensile-positive)
        structures.append(a)
        energies.append(float(e) / len(a))
        forces.append(np.asarray(f, dtype=np.float32))
        stresses.append(np.asarray(s, dtype=np.float32) * GPA)  # CHGNet wants GPa
    return structures, energies, forces, stresses


def make_dataset(structures, energies, forces, stresses, idx):
    from pymatgen.io.ase import AseAtomsAdaptor
    adaptor = AseAtomsAdaptor()
    idx = list(idx)
    return StructureData(
        structures=[adaptor.get_structure(structures[i]) for i in idx],
        energies=[energies[i] for i in idx],
        forces=[forces[i] for i in idx],
        stresses=[stresses[i] for i in idx],
        shuffle=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--structures", type=int, default=10000,
                    help="total structure visits; used to derive per-epoch steps when --max-steps-per-epoch is omitted")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None,
                    help="structures sampled each epoch; 0 means full training split")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dim", type=int, default=40)
    ap.add_argument("--n-conv", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force-loss-ratio", type=float, default=1.0)
    ap.add_argument("--stress-loss-ratio", type=float, default=0.1)
    ap.add_argument("--save-checkpoint", default=None,
                    help="copy CHGNet's selected bestE checkpoint here (CHGNet's own format, "
                         "loadable with CHGNet.from_dict(ckpt['model'])); s24 I1")
    ap.add_argument("--no-atomref", action="store_true",
                    help="disable train-split-only AtomRef energy baseline")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False

    tr = load(a.train)
    va = load(a.valid)
    te = load(a.test)
    print(f"[DATA] train={len(tr[0])} valid={len(va[0])} test={len(te[0])}")

    if a.max_steps_per_epoch is None:
        steps = min(len(tr[0]), max(1, math.ceil(a.structures / a.epochs)))
    elif a.max_steps_per_epoch == 0:
        steps = len(tr[0])
    else:
        steps = min(len(tr[0]), a.max_steps_per_epoch)

    train_ds = make_dataset(*tr, range(len(tr[0])))
    valid_ds = make_dataset(*va, range(len(va[0])))
    test_ds = make_dataset(*te, range(len(te[0])))

    train_sampler = EpochCoverageSampler(len(train_ds), steps, a.seed)
    train_loader = DataLoader(
        train_ds, batch_size=a.batch_size, sampler=train_sampler,
        collate_fn=collate_graphs, num_workers=0, pin_memory=False
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=a.batch_size, shuffle=False,
        collate_fn=collate_graphs, num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=a.batch_size, shuffle=False,
        collate_fn=collate_graphs, num_workers=0, pin_memory=False
    )

    # Fit CHGNet's linear AtomRef on TRAIN structures only, with per-atom energies.
    # This mirrors APUF's composition least-squares baseline without using pretrained refs.
    zero_ref = AtomRef(is_intensive=True)
    if not a.no_atomref:
        from pymatgen.io.ase import AseAtomsAdaptor
        adaptor = AseAtomsAdaptor()
        train_structures = [adaptor.get_structure(x) for x in tr[0]]
        zero_ref.fit(train_structures, tr[1])
    else:
        with torch.no_grad():
            zero_ref.fc.weight.zero_()
        zero_ref.fitted = True
    model = CHGNet(
        composition_model=zero_ref,
        atom_fea_dim=a.dim, bond_fea_dim=a.dim, angle_fea_dim=a.dim, n_conv=a.n_conv,
        atom_conv_hidden_dim=a.dim, bond_conv_hidden_dim=a.dim,
        mlp_hidden_dims=(a.dim, a.dim),
    )
    n_params = sum(p.numel() for p in model.parameters())

    tmp = tempfile.mkdtemp(prefix="chgnet_scratch_")
    trainer = Trainer(model=model, targets="efs", energy_loss_ratio=1.0,
                      force_loss_ratio=a.force_loss_ratio, stress_loss_ratio=a.stress_loss_ratio,
                      optimizer="Adam", scheduler="CosLR", criterion="MSE",
                      epochs=a.epochs, learning_rate=a.lr, torch_seed=a.seed,
                      use_device=device)
    t0 = time.time()
    trainer.train(train_loader, valid_loader, test_loader=None, save_dir=tmp)
    wall = time.time() - t0

    # Select the best validation-energy checkpoint, then touch test exactly once.
    best_files=[Path(tmp)/name for name in os.listdir(tmp) if name.startswith("bestE_")]
    if not best_files:
        raise RuntimeError("CHGNet trainer did not produce a bestE validation checkpoint")
    best_path=best_files[0]
    saved_checkpoint=None
    if a.save_checkpoint:
        import hashlib
        target=Path(a.save_checkpoint); target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(best_path,target)
        saved_checkpoint={"path":str(target.resolve()),"source_name":best_path.name,
                          "sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    checkpoint=torch.load(best_path,map_location="cpu",weights_only=False)
    trainer.model.load_state_dict(checkpoint["model"]["state_dict"])
    trainer.model.to(device)
    trainable_params=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    test_start=time.perf_counter()
    test_mae = trainer._validate(test_loader)
    test_eval_seconds=time.perf_counter()-test_start
    e_mae = float(test_mae["e"])            # eV/atom
    f_mae = float(test_mae["f"])            # eV/A
    s_mae_gpa = float(test_mae["s"])        # GPa
    s_mae = s_mae_gpa / GPA                 # eV/A^3
    n = len(te[0])

    try:
        from importlib.metadata import version as package_version
        chgnet_version=package_version("chgnet")
    except Exception:
        chgnet_version=None
    res = {
        "model": "CHGNet-scratch",
        "chgnet_version": chgnet_version,
        "parameters": n_params,
        "trainable_parameters": trainable_params,
        "dim": a.dim, "n_conv": a.n_conv, "lr": a.lr,
        "force_loss_ratio":a.force_loss_ratio,"stress_loss_ratio":a.stress_loss_ratio,
        "structures_seen": steps*a.epochs, "structures_per_epoch": steps,
        "batch_size": a.batch_size, "seed": a.seed,
        "sampler": "CoverageShuffle_without_replacement_cycle",
        "epoch_sample_counts": [len(x) for x in train_sampler.epoch_indices],
        # s24: the energy/force unit strings used to share the "energy"/"force" keys and
        # silently overwrote the loss weights in this record.
        "loss_profile": {"energy":1.0,"force":a.force_loss_ratio,
                         "stress":a.stress_loss_ratio,"stress_unit":"GPa",
                         "criterion":"MSE","energy_unit":"eV/atom","force_unit":"eV/A",
                         "force_reduction":"MSE pooled over all atoms of the batch (CombinedLoss)"},
        "atomref": "train_fitted_linear_composition" if not a.no_atomref else "disabled",
        "device":device,"gpu_name":torch.cuda.get_device_name(0) if device=="cuda" else None,
        "tf32":False,
        "wall_seconds": wall,
        "test_eval_seconds": test_eval_seconds,
        "best_checkpoint": best_path.name,
        "best_epoch": int(best_path.name.split("_")[1].replace("epoch","")) if best_path.name.split("_")[1].startswith("epoch") else None,
        "test": {"energy_mae_eV_atom": e_mae, "force_mae_eV_A": f_mae,
                 "stress_mae_eV_A3": s_mae, "stress_mae_GPa": s_mae_gpa},
        "test_frames": int(n),
        "checkpoint": saved_checkpoint,
        "structures_per_second": steps*a.epochs/max(wall,1e-9),
        "provenance": run_provenance(device=device),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
