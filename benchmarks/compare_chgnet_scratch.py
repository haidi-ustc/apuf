#!/usr/bin/env python3
"""CHGNet from-scratch, size-matched comparison on the APUF-Lite Li split.

Trains a width-reduced CHGNet (72,639 params vs APUF 75,661 / M3GNet 75,593) on exactly N
sampled training structures with the same batch size and seed as the APUF/MatterSim runs,
using CHGNet's own Trainer (its normalisation, CosLR, MSE on e/f/s). A zero AtomRef is used
so nothing pretrained leaks in.

Usage:
  compare_chgnet_scratch.py --train t.extxyz --valid v.extxyz --test te.extxyz \
      --structures 10000 --batch-size 8 --epochs 1 --seed 42 --device cuda --out out.json
"""
import argparse, json, random, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from chgnet.data.dataset import StructureData, get_loader
from chgnet.model.composition_model import AtomRef
from chgnet.model.model import CHGNet
from chgnet.trainer import Trainer

GPA = 160.21766208  # eV/A^3 per GPa


def load(path):
    frames = read(path, index=":")
    structures, energies, forces, stresses = [], [], [], []
    for a in frames:
        e = a.get_potential_energy()
        f = a.get_forces()
        s = a.get_stress(voigt=False)  # eV/A^3, ASE convention (positive = compression)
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
    ap.add_argument("--structures", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dim", type=int, default=40)
    ap.add_argument("--n-conv", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    tr = load(a.train)
    va = load(a.valid)
    te = load(a.test)
    print(f"[DATA] train={len(tr[0])} valid={len(va[0])} test={len(te[0])}")

    # sample with replacement to hit exactly N structures seen
    idx = [rng.randrange(len(tr[0])) for _ in range(a.structures)]
    train_ds = make_dataset(*tr, idx)
    valid_ds = make_dataset(*va, range(len(va[0])))
    test_ds = make_dataset(*te, range(len(te[0])))

    train_loader = get_loader(train_ds, batch_size=a.batch_size, num_workers=0, pin_memory=False)
    valid_loader = get_loader(valid_ds, batch_size=a.batch_size, num_workers=0, pin_memory=False)
    test_loader = get_loader(test_ds, batch_size=a.batch_size, num_workers=0, pin_memory=False)

    # Fit the elemental reference from the TRAINING data only (APUF fits the same way, and
    # MatterSim's AtomScaling is fitted on train too), then freeze it: no pretrained prior.
    zero_ref = AtomRef(is_intensive=True)
    with torch.no_grad():
        zero_ref.fc.weight.zero_()
        if len(set(int(a.numbers[0]) for a in tr[0])) == 1:
            z = int(tr[0][0].numbers[0])
            zero_ref.fc.weight[0, z - 1] = float(np.mean(tr[1]))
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
                      force_loss_ratio=1.0, stress_loss_ratio=0.1,
                      optimizer="Adam", scheduler="CosLR", criterion="MSE",
                      epochs=a.epochs, learning_rate=a.lr, torch_seed=a.seed,
                      use_device=a.device)
    t0 = time.time()
    trainer.train(train_loader, valid_loader, test_loader=test_loader, save_dir=tmp)
    wall = time.time() - t0

    test_mae = trainer._validate(test_loader)
    e_mae = float(test_mae["e"])            # eV/atom
    f_mae = float(test_mae["f"])            # eV/A
    s_mae_gpa = float(test_mae["s"])        # GPa
    s_mae = s_mae_gpa / GPA                 # eV/A^3
    n = len(te[0])

    res = {
        "model": "CHGNet-scratch",
        "parameters": n_params,
        "dim": a.dim, "n_conv": a.n_conv, "lr": a.lr,
        "structures_seen": a.structures, "batch_size": a.batch_size, "seed": a.seed,
        "wall_seconds": wall,
        "test": {"energy_mae_eV_atom": e_mae, "force_mae_eV_A": f_mae,
                 "stress_mae_eV_A3": s_mae, "stress_mae_GPa": s_mae_gpa},
        "test_frames": int(n),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
