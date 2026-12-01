"""Matched ASE evaluation of APUF-Invariant and a MatterSim checkpoint.

The user-supplied MatterSim source tree is an implementation source, not a
pretrained checkpoint. Install it in an isolated MatterSim environment and
provide its pretrained checkpoint path to enable that comparison.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
try:
    from ase.calculators.calculator import Calculator
    ASE_AVAILABLE=True
except ImportError:
    Calculator=object
    ASE_AVAILABLE=False
from src.apuf_invariant import APUFInvariant, energy_force_stress, model_from_config
from src.data_pipeline import load_ase_atoms
from src.neighbors import CachedNeighborGraph


class APUFCalculator(Calculator):
    implemented_properties=["energy","free_energy","forces","stress"]
    def __init__(self,model,device="cpu",neighbor_skin=0.5,**kwargs):
        if not ASE_AVAILABLE:
            raise RuntimeError("ASE is required for APUF ASE calculator inference")
        super().__init__(**kwargs); self.model=model; self.device=device
        self.neighbor_cache=CachedNeighborGraph(model.cutoff,neighbor_skin)
        self._cpu_graph=None
        self._device_graph=None
    def calculate(self,atoms=None,properties=("energy","forces","stress"),system_changes=None):
        super().calculate(atoms,properties,system_changes)
        dtype=next(self.model.parameters()).dtype
        z=torch.tensor(atoms.numbers,dtype=torch.long,device=self.device)
        p=torch.tensor(atoms.positions,dtype=dtype,device=self.device)
        c=torch.tensor(atoms.cell.array,dtype=dtype,device=self.device)
        pbc=tuple(bool(x) for x in atoms.pbc)
        graph=self.neighbor_cache.get(atoms)
        if graph is not self._cpu_graph:
            self._cpu_graph=graph
            self._device_graph=(
                graph[0].to(device=self.device),
                graph[1].to(device=self.device,dtype=dtype)
            )
        edge_index,edge_shifts=self._device_graph
        with torch.enable_grad():
            e,f,s=energy_force_stress(
                self.model,z,p,c,create_graph=False,pbc=pbc,
                edge_index=edge_index,edge_shifts=edge_shifts
            )
        self.results.update(
            energy=float(e.detach().cpu()),
            free_energy=float(e.detach().cpu()),
            forces=f.detach().cpu().numpy(),
            stress=(s.detach().cpu().numpy() if s is not None else np.zeros((3,3)))
        )


def load_apuf(path,device):
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model=model_from_config(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model


def metric(pred,ref):
    return float(np.mean(np.abs(np.asarray(pred)-np.asarray(ref))))


def evaluate(calc, structures, label):
    e_mae=[]; f_mae=[]; s_mae=[]; times=[]
    # Warm up JIT / CUDA before measuring steady-state latency.
    if structures:
        warm=structures[0].copy()
        warm.calc=calc
        warm.get_potential_energy()
        warm.get_forces()
        warm.get_stress(voigt=False)
    for atoms in structures:
        atoms=atoms.copy(); atoms.calc=calc
        t=time.perf_counter()
        e=atoms.get_potential_energy()
        f=atoms.get_forces()
        s=atoms.get_stress(voigt=False)
        times.append(time.perf_counter()-t)
        # Labels are read from original structures before calculator assignment in caller.
        ref=atoms.info
        if "energy_ref" in ref: e_mae.append(abs(e-ref["energy_ref"])/len(atoms))
        if "forces_ref" in ref: f_mae.append(metric(f,ref["forces_ref"]))
        if "stress_ref" in ref: s_mae.append(metric(s,ref["stress_ref"]))
    return {"model":label,"energy_mae_eV_atom":float(np.mean(e_mae)) if e_mae else None,
            "force_mae_eV_A":float(np.mean(f_mae)) if f_mae else None,
            "stress_mae_eV_A3":float(np.mean(s_mae)) if s_mae else None,
            "latency_s_per_structure":float(np.mean(times)),"structures":len(structures)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--test",required=True,help="ASE extxyz test structures with reference labels")
    ap.add_argument("--apuf",required=True,help="APUF checkpoint from train_apuf.py")
    ap.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    ap.add_argument("--mattersim-checkpoint",default=None)
    ap.add_argument("--neighbor-skin",type=float,default=0.5)
    ap.add_argument("--out",default="results/comparison.json")
    args=ap.parse_args()
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if not ASE_AVAILABLE:
        raise RuntimeError("ASE is required. Install project requirements before comparing models.")
    structures,loader_name=load_ase_atoms(args.test)
    print(f"dataset_loader={loader_name}")
    # Capture references before attaching calculators.
    for a in structures:
        try: a.info["energy_ref"]=float(a.get_potential_energy())
        except Exception: pass
        try: a.info["forces_ref"]=a.get_forces().tolist()
        except Exception: pass
        try:
            if bool(np.asarray(a.pbc).any()):
                a.info["stress_ref"]=a.get_stress(voigt=False).tolist()
        except Exception: pass

    apuf=load_apuf(args.apuf,device)
    apuf_calc=APUFCalculator(apuf,device,neighbor_skin=args.neighbor_skin)
    reports=[evaluate(apuf_calc,structures,"APUF-Invariant")]
    reports[0]["neighbor_rebuilds"]=apuf_calc.neighbor_cache.rebuild_count
    reports[0]["neighbor_build_seconds"]=apuf_calc.neighbor_cache.build_seconds
    reports[0]["neighbor_skin_A"]=args.neighbor_skin
    if args.mattersim_checkpoint:
        try:
            from mattersim.forcefield import MatterSimCalculator
        except Exception as exc:
            raise RuntimeError("MatterSim is not importable in this Python environment. Install the supplied MatterSim source in a separate compatible environment.") from exc
        ms_calc=MatterSimCalculator.from_checkpoint(load_path=args.mattersim_checkpoint,device=device)
        reports.append(evaluate(ms_calc,structures,"MatterSim"))
    else:
        print("MatterSim comparison skipped: pass --mattersim-checkpoint with a compatible pretrained .pth checkpoint.")
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    payload={"device":device,"reports":reports,
             "note":"APUF uses a cached ASE sparse neighbor graph with cutoff+skin; rebuild count and graph-build time are reported. Use the same labeled test structures, device and precision. Latency includes E/F/stress and any graph rebuild on that structure."}
    out.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(payload,indent=2))


if __name__=="__main__": main()
