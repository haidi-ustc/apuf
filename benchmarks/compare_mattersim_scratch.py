"""Size-matched, from-scratch MatterSim (M3Gnet) baseline on APUF's split.

Trains a freshly initialised M3Gnet (no pretrained weights) with MatterSim's
own Potential.train_model loop on the same train/valid/test extxyz files and
the same structure budget as the APUF reference run, then evaluates the
best-validation model on the test split with the same metric definitions as
train_apuf.evaluate(). Protocol: docs/MATTERSIM_COMPARISON.md.

Exits with status 3 and a clear message when mattersim (or torch/ase) is not
importable, so it is harmless on machines without them.

Requires Python >= 3.9.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSING_EXIT = 3


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True, help="train extxyz (same file train_apuf.py uses)")
    ap.add_argument("--valid", required=True, help="validation extxyz")
    ap.add_argument("--test", required=True, help="test extxyz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=1000,
                    help="structures sampled per epoch; same meaning and sampler as "
                         "train_apuf.py --max-steps-per-epoch (0 = all training structures)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="structures per optimizer update (APUF reference: 8)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default="results/mattersim_scratch.json")
    # Size-matched M3Gnet (75,593 parameters with these values).
    ap.add_argument("--num-blocks", type=int, default=3)
    ap.add_argument("--units", type=int, default=36)
    ap.add_argument("--max-l", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=3)
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--threebody-cutoff", type=float, default=4.0)
    # MatterSim's own training recipe (Potential / train_model defaults).
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam lr (Potential default 1e-3)")
    ap.add_argument("--loss", choices=["mse", "huber"], default="mse",
                    help="train_model default is MSE; MatterSim's finetune script uses Huber(0.01)")
    ap.add_argument("--force-loss-ratio", type=float, default=1.0)
    ap.add_argument("--stress-loss-ratio", type=float, default=0.1,
                    help="weight on the stress MSE in GPa^2 (MatterSim convention)")
    ap.add_argument("--no-normalize", action="store_true",
                    help="skip all AtomScaling (not recommended for normal comparison)")
    ap.add_argument("--normalize-forces", action="store_true",
                    help="also apply per-species force RMS scaling; default is raw force units")
    ap.add_argument("--save-checkpoint", default=None,
                    help="write the selected (best-validation, EMA) weights and the constructor "
                         "config here, loadable by tools/comparator_per_frame.py (s24 I1)")
    ap.add_argument("--apuf-summary", default=None,
                    help="optional training_timing.json from train_apuf.py to print side by side")
    a = ap.parse_args(argv)
    if a.batch_size < 1 or a.epochs < 1 or a.max_steps < 0:
        ap.error("--batch-size and --epochs must be >= 1, --max-steps >= 0")
    return a


def _import_stack():
    """Import torch/ase/mattersim lazily; return modules or None with a reason."""
    try:
        import numpy as np
        import torch
        from ase.io import read
        from ase.units import GPa
        from torch_geometric.loader import DataLoader
        from mattersim.datasets.utils.build import build_dataloader
        from mattersim.forcefield.m3gnet.m3gnet import M3Gnet
        from mattersim.forcefield.m3gnet.scaling import AtomScaling
        from mattersim.forcefield.potential import Potential, batch_to_dict
    except ImportError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return dict(np=np, torch=torch, read=read, GPa=GPa, DataLoader=DataLoader,
                build_dataloader=build_dataloader, M3Gnet=M3Gnet,
                AtomScaling=AtomScaling, Potential=Potential,
                batch_to_dict=batch_to_dict), None


def load_labelled(path, m):
    """ASE extxyz -> (atoms, energies eV, forces eV/A, stresses eV/A^3 ASE sign).

    Fails loudly on any frame without a finite energy, force or stress label.
    """
    np = m["np"]
    frames = m["read"](str(path), index=":", format="extxyz")
    if not frames:
        raise ValueError(f"{path}: no frames")
    energies, forces, stresses = [], [], []
    for i, atoms in enumerate(frames):
        try:
            e = float(atoms.get_potential_energy())
            f = np.asarray(atoms.get_forces(apply_constraint=False), dtype=np.float64)
            s = np.asarray(atoms.get_stress(voigt=False), dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"{path}: frame {i} lacks an energy/force/stress label ({exc})") from exc
        if not math.isfinite(e) or f.shape != (len(atoms), 3) or s.shape != (3, 3) \
                or not np.isfinite(f).all() or not np.isfinite(s).all():
            raise ValueError(f"{path}: frame {i} has a missing or non-finite label")
        energies.append(e); forces.append(f); stresses.append(s)
    return frames, energies, forces, stresses


def graphs_for(atoms, energies, forces, stresses, a, m):
    """Convert once with MatterSim's own converter; stresses go in as GPa."""
    loader = m["build_dataloader"](
        atoms, energies, forces, [s/m["GPa"] for s in stresses],
        cutoff=a.cutoff, threebody_cutoff=a.threebody_cutoff,
        batch_size=a.batch_size, model_type="m3gnet", shuffle=False, only_inference=False)
    graphs = list(loader.dataset)
    if len(graphs) != len(atoms):
        raise RuntimeError(f"MatterSim converter dropped {len(atoms)-len(graphs)} of {len(atoms)} "
                           "frames; labels would be misaligned")
    return graphs


def epoch_indices(n_train, a):
    """Exactly train_apuf.py's per-epoch selection (CoverageShuffle, same seed)."""
    from train_apuf import CoverageShuffle
    sampler = CoverageShuffle(n_train, a.seed)
    steps = min(n_train, a.max_steps) if a.max_steps else n_train
    for epoch in range(1, a.epochs + 1):
        if steps == n_train:
            idx = list(range(n_train)); random.Random(a.seed + epoch).shuffle(idx)
        else:
            idx = sampler.take(steps)
        yield epoch, idx


def evaluate(potential, graphs, a, m, device):
    """Same definitions as train_apuf.evaluate(): per-structure |dE|/N averaged,
    force MAE over all components, stress MAE over all 9 components in eV/A^3."""
    torch = m["torch"]
    loader = m["DataLoader"](graphs, batch_size=a.batch_size, shuffle=False)
    potential.model.eval()
    e_sum = f_sum = s_sum = 0.0
    e_n = f_n = s_n = 0
    for batch in loader:
        batch = batch.to(device)
        inp = m["batch_to_dict"](batch, device=device)
        out = potential.forward(inp, include_forces=True, include_stresses=True)
        natoms = batch.num_atoms.double()
        e_sum += float(((out["total_energy"].double() - batch.energy.double()).abs()/natoms).sum())
        e_n += int(natoms.numel())
        f_sum += float((out["forces"].double() - batch.forces.double()).abs().sum())
        f_n += int(batch.forces.numel())
        s_err = (out["stresses"].double() - batch.stress.double())*m["GPa"]  # GPa -> eV/A^3
        s_sum += float(s_err.abs().sum())
        s_n += int(batch.stress.numel())
    stress_eV_A3=s_sum/s_n
    return {"energy_mae_eV_atom": e_sum/e_n, "force_mae_eV_A": f_sum/f_n,
            "stress_mae_eV_A3": stress_eV_A3,
            "stress_mae_GPa": stress_eV_A3 / m["GPa"]}


def constant_predictor_mae(train_atoms, train_e, test_atoms, test_e):
    """Training-mean energy per atom predicted for every test frame (as in the docs)."""
    mu = sum(e/len(x) for x, e in zip(train_atoms, train_e))/len(train_atoms)
    return sum(abs(e/len(x) - mu) for x, e in zip(test_atoms, test_e))/len(test_atoms)


def print_table(rows):
    cols = ["model", "parameters", "train_wall_s", "E_MAE_eV_atom", "F_MAE_eV_A",
            "S_MAE_eV_A3", "E/const"]
    print(" | ".join(cols))
    for r in rows:
        def f(v, fmt):
            return "-" if v is None else format(v, fmt)
        print(" | ".join([r["model"], f(r.get("parameters"), ","), f(r.get("train_wall_s"), ".1f"),
                          f(r.get("E"), ".4f"), f(r.get("F"), ".4f"), f(r.get("S"), ".5f"),
                          f(r.get("E_ratio"), ".3f")]))


def main(argv=None):
    a = parse_args(argv)
    m, why = _import_stack()
    if m is None:
        print(f"[MATTERSIM] not available ({why}). This comparison needs mattersim, torch, "
              "torch_geometric and ase in the active environment; nothing was run.",
              file=sys.stderr)
        return MISSING_EXIT
    sys.path.insert(0, str(ROOT))
    np, torch = m["np"], m["torch"]
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else \
        ("cpu" if a.device == "auto" else a.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(a.seed); torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False

    t0 = time.perf_counter()
    tr = load_labelled(a.train, m); va = load_labelled(a.valid, m); te = load_labelled(a.test, m)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    g_tr = graphs_for(*tr, a, m); g_va = graphs_for(*va, a, m); g_te = graphs_for(*te, a, m)
    convert_s = time.perf_counter() - t0
    print(f"[DATA] train={len(g_tr)} valid={len(g_va)} test={len(g_te)} "
          f"load_seconds={load_s:.1f} graph_seconds={convert_s:.1f}", flush=True)

    model = m["M3Gnet"](num_blocks=a.num_blocks, units=a.units, max_l=a.max_l, max_n=a.max_n,
                        cutoff=a.cutoff, threebody_cutoff=a.threebody_cutoff, device=device)
    if not a.no_normalize:
        # Common comparison profile: fit the elemental energy reference on TRAIN only,
        # but keep force targets in physical eV/A unless explicitly requested otherwise.
        model.set_normalizer(m["AtomScaling"](
            atoms=tr[0], total_energy=tr[1], forces=tr[2], verbose=False, max_z=model.max_z,
            scale_key=("per_species_forces_rms" if a.normalize_forces else None),
            shift_key="per_species_energy_mean_linear_reg",
            device=device))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    potential = m["Potential"](model, optimizer=None, scheduler="StepLR", device=device, lr=a.lr)
    loss = torch.nn.MSELoss() if a.loss == "mse" else torch.nn.HuberLoss(delta=0.01)
    print(f"[MODEL] M3Gnet parameters={n_params} blocks={a.num_blocks} units={a.units} "
          f"max_l={a.max_l} max_n={a.max_n} normalize={not a.no_normalize} pretrained=False",
          flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    # train_model's save_model() reads save_path/best_model.pth even with
    # save_checkpoint=False; give it a fresh empty directory so no stale file
    # can trigger early stopping.
    state_dir = Path(tempfile.mkdtemp(prefix="mattersim_state_", dir=str(out.parent)))
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    history = []
    val_loader = m["DataLoader"](g_va, batch_size=a.batch_size, shuffle=False)
    t_train = time.perf_counter()
    try:
        for epoch, idx in epoch_indices(len(g_tr), a):
            loader = m["DataLoader"]([g_tr[i] for i in idx], batch_size=a.batch_size, shuffle=False)
            # One epoch of MatterSim's own loop: Adam, grad clip 1.0, EMA,
            # StepLR per epoch, validation with EMA weights.
            potential.train_model(
                loader, val_loader,
                loss=loss, include_energy=True, include_forces=True, include_stresses=True,
                force_loss_ratio=a.force_loss_ratio, stress_loss_ratio=a.stress_loss_ratio,
                epochs=epoch, early_stop_patience=10**9, metric_name="val_loss",
                save_checkpoint=False, save_path=str(state_dir), seed=a.seed)
            vm = dict(potential.validation_metrics)
            row = {"epoch": epoch, "structures": len(idx),
                   "val_loss": float(vm["loss"]),
                   "val_energy_mae_eV_atom_batchmean": float(vm["MAE_energy"]),
                   "val_force_mae_eV_A_batchmean": float(vm["MAE_force"]),
                   "val_stress_mae_eV_A3_batchmean": float(vm["MAE_stress"])*m["GPa"],
                   "elapsed_seconds": time.perf_counter() - t_train}
            if row["val_loss"] < best["val_loss"]:
                with potential.ema.average_parameters():
                    best = {"val_loss": row["val_loss"], "epoch": epoch,
                            "state": {k: v.detach().clone() for k, v in potential.model.state_dict().items()}}
            history.append(row)
            print("[EPOCH] " + json.dumps(row), flush=True)
        if device == "cuda": torch.cuda.synchronize()
        train_wall = time.perf_counter() - t_train
    finally:
        shutil.rmtree(state_dir, ignore_errors=True)

    # Test the best-validation EMA weights, as train_apuf.py tests its best checkpoint.
    potential.model.load_state_dict(best["state"])
    saved_checkpoint = None
    if a.save_checkpoint:
        ckpt_path = Path(a.save_checkpoint); ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"framework": "mattersim", "mattersim_version": _mattersim_version(),
                    "state_dict": best["state"], "best_epoch": best["epoch"],
                    "selection": "lowest MatterSim val_loss, EMA weights",
                    "model_config": {"num_blocks": a.num_blocks, "units": a.units, "max_l": a.max_l,
                                     "max_n": a.max_n, "cutoff": a.cutoff,
                                     "threebody_cutoff": a.threebody_cutoff},
                    "normalizer": {"present": not a.no_normalize,
                                   "note": "AtomScaling buffers (scale, shift) are in state_dict"},
                    "loss": {"force_loss_ratio": a.force_loss_ratio,
                             "stress_loss_ratio": a.stress_loss_ratio, "loss": a.loss}}, ckpt_path)
        import hashlib
        saved_checkpoint = {"path": str(ckpt_path.resolve()),
                            "sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest()}
    t0 = time.perf_counter()
    test = evaluate(potential, g_te, a, m, device)
    test_s = time.perf_counter() - t0
    const = constant_predictor_mae(tr[0], tr[1], te[0], te[1])
    steps = min(len(g_tr), a.max_steps) if a.max_steps else len(g_tr)
    result = {
        "model": "M3Gnet (MatterSim, from scratch)", "pretrained_weights": False,
        "mattersim_version": _mattersim_version(), "torch_version": torch.__version__,
        "device": device, "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "parameters": n_params,
        "config": {"num_blocks": a.num_blocks, "units": a.units, "max_l": a.max_l, "max_n": a.max_n,
                   "cutoff": a.cutoff, "threebody_cutoff": a.threebody_cutoff,
                    "normalize": not a.no_normalize,
                    "force_rms_normalization": bool(a.normalize_forces and not a.no_normalize),
                    "tf32": False,
                    "energy_reference": "train_only_per_species_linear_regression" if not a.no_normalize else "none",
                    "lr": a.lr, "loss": a.loss,
                   "force_loss_ratio": a.force_loss_ratio,
                    "stress_loss_ratio": a.stress_loss_ratio, "stress_loss_unit": "GPa",
                    "energy_loss_ratio": 1.0, "optimizer": "Adam(eps=1e-7)",
                   "scheduler": "StepLR(step_size=10, gamma=0.95) per epoch",
                   "grad_clip": 1.0, "ema_decay": 0.99},
        "budget": {"epochs": a.epochs, "structures_per_epoch": steps,
                   "structures_total": steps*a.epochs, "batch_size": a.batch_size,
                   "optimizer_updates": a.epochs*math.ceil(steps/a.batch_size),
                   "sampler": "train_apuf.CoverageShuffle", "seed": a.seed},
        "split": {"train": str(a.train), "valid": str(a.valid), "test": str(a.test),
                  "counts": [len(g_tr), len(g_va), len(g_te)]},
        "best_epoch": best["epoch"], "selection": "lowest MatterSim val_loss, EMA weights",
        "test_metrics": test, "test_constant_predictor_energy_mae_eV_atom": const,
        "test_energy_mae_over_constant": test["energy_mae_eV_atom"]/const if const > 0 else None,
        "train_wall_seconds": train_wall, "data_load_seconds": load_s,
        "graph_conversion_seconds": convert_s, "test_eval_seconds": test_s,
        "gpu_peak_memory_mb": torch.cuda.max_memory_allocated()/1024**2 if device == "cuda" else None,
        "history": history,
        "checkpoint": saved_checkpoint,
        "structures_per_second": steps*a.epochs/max(train_wall, 1e-9),
        "provenance": _provenance(device),
    }
    rows = [{"model": "M3Gnet-scratch", "parameters": n_params, "train_wall_s": train_wall,
             "E": test["energy_mae_eV_atom"], "F": test["force_mae_eV_A"],
             "S": test["stress_mae_eV_A3"], "E_ratio": result["test_energy_mae_over_constant"]}]
    if a.apuf_summary:
        s = json.loads(Path(a.apuf_summary).read_text(encoding="utf-8"))
        tm = s.get("test_metrics") or {}
        result["apuf_summary"] = {"path": a.apuf_summary, "test_metrics": tm,
                                  "parameters": s.get("parameters"),
                                  "training_wall_seconds": s.get("training_wall_seconds")}
        rows.append({"model": "APUF", "parameters": s.get("parameters"),
                     "train_wall_s": s.get("training_wall_seconds"),
                     "E": tm.get("energy_mae_eV_atom"), "F": tm.get("force_mae_eV_A"),
                     "S": tm.get("stress_mae_eV_A3"),
                     "E_ratio": tm["energy_mae_eV_atom"]/const if tm.get("energy_mae_eV_atom") is not None and const > 0 else None})
    rows.append({"model": "constant", "E": const, "E_ratio": 1.0})
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[TEST] split=test frames={len(g_te)} constant_predictor_E_MAE={const:.4f} eV/atom")
    print_table(rows)
    print(f"[OUT] {out}")
    return 0


def _provenance(device):
    sys.path.insert(0, str(ROOT))
    from tools.provenance import run_provenance
    return run_provenance(device=device)


def _mattersim_version():
    try:
        from importlib.metadata import version
        return version("mattersim")
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
