"""v0.7.1 diagnostics: cache profiling and exactness gates for the neighbour graph.

Subcommands (each prints one JSON object; exit code 0 = gate passed or
report-only, 1 = a parity gate failed, 2 = the check was vacuous):

  profile-cache  per-phase, CUDA-synchronized make_cache timing over the
                 train/valid/test splits, with per-split edge counts.
  graph-parity   per-frame multiset comparison of directed (i, j, S) rows,
                 numpy builder vs real ASE, over train/valid/test geometry.
  eval-ckpt      evaluate a checkpoint under several (skin, builder) graph
                 configurations; per-frame E/atom, per-component F and S
                 compared with config 0.
  grad-parity    parameter gradients of the training loss (create_graph=True,
                 loss.backward(), via train_apuf.training_sample_loss) under
                 several graph configurations, compared with config 0.

Rules this tool follows (s10 rev-2 gate):
  * Test is terminal. Model evaluation (eval-ckpt, grad-parity) never picks a
    split by itself: --split is required and test is used only when the
    driver passes --split test. profile-cache and graph-parity touch all
    three splits' geometry because the cache-time gate covers all three; they
    never evaluate a model or read labels into a decision.
  * TF32 defaults to off, matching the v0.7.2 trainer. A skin of 1e-3 A is a margin, not a proof. --fixture straddle provides a
    pair whose float64 distance is outside the cutoff while its float32
    recomputation is inside, and both parity checks run on it.
  * TF32 mirrors the trainer (off by default in v0.7.2) unless --tf32 says otherwise; the
    output records the setting and a probe of whether matmuls were rounded.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import argparse, json, time
from pathlib import Path

import numpy as np

SPLITS=("train","valid","test")
# s10 rev-2 F5 tolerances (per frame / per component).
EVAL_RTOL=1e-5
EVAL_ATOL={"energy_per_atom":1e-6,"force":1e-6,"stress":1e-8}
# s10 rev-2 S2/S3 gradient-parity tolerances.
GRAD_RTOL=1e-4
GRAD_ATOL=1e-7


# --------------------------------------------------------------------- setup

def _torch():
    import torch
    return torch


def _device(name):
    torch=_torch()
    if name=="auto":
        name="cuda" if torch.cuda.is_available() else "cpu"
    if name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _configure_tf32(device, mode):
    """Mirror train_apuf.py (TF32 off by default in v0.7.2) unless overridden."""
    torch=_torch()
    enabled=False if mode=="trainer" else (mode=="on")
    torch.backends.cuda.matmul.allow_tf32=enabled
    torch.backends.cudnn.allow_tf32=enabled
    probe=None
    if device.type=="cuda":
        g=torch.Generator(device="cpu").manual_seed(0)
        x=(torch.rand((64,3),generator=g,dtype=torch.float32)*20.0-10.0).to(device)
        eye=torch.eye(3,dtype=torch.float32,device=device)
        probe=float((x@eye-x).abs().max().item())
    return {"tf32_mode":mode,"tf32_enabled":enabled,
            "matmul_identity_max_abs_error_A":probe}


def _sync(device):
    torch=_torch()
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def _load_split(split_dir, split, first=None):
    from src.data_pipeline import load_ase_atoms
    path=Path(split_dir)/f"{split}.extxyz"
    if not path.exists():
        raise FileNotFoundError(f"missing split file {path}")
    atoms,_=load_ase_atoms(str(path))
    if first is not None:
        atoms=atoms[:first]
    return atoms


_FIXTURE_ENV=np.array([[2.4,0.3,-0.5],[-1.2,2.6,0.4],[0.5,-2.2,2.0],[-2.0,-0.8,-2.3]])


def straddle_fixture(cutoff, seed=0, max_trials=200000):
    """Periodic Li structure containing a genuine float32 cutoff straddle.

    Returns (atoms, info). One pair (info["pair"]) has float64 distance
    d64 in (cutoff, cutoff + 1e-3) while the model's float32 recomputation
    pos_i - (pos_j + S@lat) on CPU gives d32 < cutoff. Coordinates are
    unwrapped (4-7 lattice vectors from the origin) but small enough that the
    float32 precision guard does not escalate the skin, so a 1e-3 A skin is
    what keeps the edge. Zero labels are attached so training-loss gradients
    can be formed; the labels carry no physical meaning.
    """
    torch=_torch()
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    rng=np.random.default_rng(seed)
    length=11.5
    cell=np.eye(3)*length
    for _ in range(max_trials):
        base=rng.uniform(46.0,80.0,size=3)
        direction=rng.normal(size=3); direction/=np.linalg.norm(direction)
        second=base+(cutoff+rng.uniform(1e-8,4e-6))*direction
        d64=float(np.linalg.norm(second-base))
        if not (cutoff<d64<cutoff+1e-3):
            continue
        # Environment atoms so energy, forces and stress are non-trivial.
        env=base+_FIXTURE_ENV
        positions=np.concatenate((np.stack((base,second)),env),axis=0)
        gaps=np.linalg.norm(positions[:,None,:]-positions[None,:,:],axis=-1)
        if gaps[np.triu_indices(len(positions),1)].min()<1.5:
            continue
        # The model's float32 path: pos_i - (pos_j + S@lat) with S = 0.
        p32=torch.tensor(positions[:2],dtype=torch.float32)
        lat32=torch.tensor(cell,dtype=torch.float32)
        d32=float(torch.linalg.vector_norm(p32[0]-(p32[1]+torch.zeros(3)@lat32)))
        if d32<cutoff:
            break
    else:
        raise RuntimeError("no float32 straddle found; widen the search")
    atoms=Atoms(numbers=[3]*len(positions),positions=positions,cell=cell,pbc=True)
    atoms.calc=SinglePointCalculator(atoms,energy=0.0,forces=np.zeros((len(atoms),3)),
                                     stress=np.zeros((3,3)))
    return atoms,{"pair":[0,1],"d64":d64,"d32":d32,"cutoff":float(cutoff),"cell_A":length}


def _model_from_args(args, device):
    torch=_torch()
    from src.apuf_invariant import APUFInvariant, model_from_config
    if args.ckpt:
        ckpt=torch.load(args.ckpt,map_location=device,weights_only=False)
        model=model_from_config(ckpt["config"])
        model.load_state_dict(ckpt["state_dict"],strict=True)
        source={"ckpt":str(args.ckpt),"code_version":ckpt.get("code_version"),
                "config":ckpt["config"]}
    else:
        from train_apuf import build_arg_parser
        d=build_arg_parser().parse_args([])
        torch.manual_seed(args.random_init_seed)
        model=APUFInvariant(max_z=118,hidden=d.hidden,rank=d.rank,radial_channels=d.radial_channels,
                            cutoff=args.cutoff,radial_scalars=d.radial_scalars,
                            radial_species=d.radial_species,angular_quadrupole=d.angular_quadrupole,
                            angular_species_rank=d.angular_species_rank)
        source={"random_init_seed":args.random_init_seed,"cutoff":args.cutoff}
    model=model.to(device=device,dtype=torch.float32)
    model.eval()
    return model,source


def _configs(args):
    skins=list(args.skins)
    builders=list(args.builders)
    if len(skins)>1 and len(builders)>1 and len(skins)!=len(builders):
        raise SystemExit("--skins and --builders must have equal length when both list several values")
    n=max(len(skins),len(builders))
    skins=skins*n if len(skins)==1 else skins
    builders=builders*n if len(builders)==1 else builders
    return [{"skin":float(s),"builder":b} for s,b in zip(skins,builders)]


def _structures(args):
    """[(name, atoms_list)] for eval-ckpt / grad-parity; explicit selection only."""
    if args.fixture:
        atoms,info=straddle_fixture(args.cutoff_for_fixture)
        return [("fixture_straddle",[atoms])],info
    if not args.split:
        raise SystemExit("choose --split (repeatable) or --fixture straddle; no split is implied")
    if args.first is not None and "train" not in args.split:
        raise SystemExit("--first applies to the train split only")
    out=[]
    for split in args.split:
        first=args.first if split=="train" else None
        out.append((split if first is None else f"train_first{first}",
                    _load_split(args.split_dir,split,first)))
    return out,None


# ------------------------------------------------------------ profile-cache

def cmd_profile_cache(args):
    torch=_torch()
    from train_apuf import make_cache
    device=_device(args.device)
    tf32=_configure_tf32(device,args.tf32)
    t=time.perf_counter()
    splits={name:_load_split(args.split_dir,name) for name in SPLITS}
    load_seconds=time.perf_counter()-t
    timings={}; stats={}
    _sync(device)
    t=time.perf_counter()
    for name in SPLITS:
        stats[name]={}
        make_cache(splits[name],device,args.cutoff,neighbor_backend="sparse",
                   neighbor_skin=args.skin,neighbor_builder=args.builder,
                   stats=stats[name],timings=timings)
    _sync(device)
    total=time.perf_counter()-t
    phase_sum=sum(timings.values())
    report={
        "command":"profile-cache","device":str(device),**tf32,
        "cutoff":args.cutoff,"skin":args.skin,"builder_requested":args.builder,
        "data_load_seconds":load_seconds,
        "cache_seconds_synchronized_all_splits":total,
        "phase_seconds":timings,
        "phase_fraction":{k:v/max(phase_sum,1e-12) for k,v in timings.items()},
        "graph_fraction":timings.get("graph",0.0)/max(phase_sum,1e-12),
        "pin_plus_transfer_fraction":(timings.get("pin",0.0)+timings.get("transfer",0.0))/max(phase_sum,1e-12),
        "per_split":{name:{**st,"mean_directed_degree":st["edges"]/max(st["atoms"],1)}
                     for name,st in stats.items()},
        "note":"phase times include a CUDA synchronize per phase, so they over-state "
               "an unprofiled cache slightly; cache_seconds_synchronized_all_splits is the gate value",
    }
    return report,0


# ------------------------------------------------------------- graph-parity

def cmd_graph_parity(args):
    from src.neighbors import _ase_neighbor_graph, numpy_neighbor_arrays, numpy_builder_plan, edge_rows
    radius=float(args.cutoff)+float(args.skin)
    report={"command":"graph-parity","cutoff":args.cutoff,"skin":args.skin,"per_split":{}}
    mismatched=0; covered=0; frames=0
    for name in SPLITS:
        atoms_list=_load_split(args.split_dir,name)
        st={"frames":len(atoms_list),"numpy_covered":0,"numpy_declined":{},"mismatched_frames":[],
            "edges_ase":0,"edges_numpy":0,"seconds_ase":0.0,"seconds_numpy":0.0}
        for index,atoms in enumerate(atoms_list):
            t=time.perf_counter()
            ei,es=_ase_neighbor_graph(atoms,args.cutoff,args.skin)
            st["seconds_ase"]+=time.perf_counter()-t
            ase_rows=edge_rows(ei.numpy(),es.numpy())
            st["edges_ase"]+=int(ase_rows.shape[0])
            _shell,reason=numpy_builder_plan(atoms.positions,atoms.cell.array,atoms.pbc,radius)
            if reason is not None:
                st["numpy_declined"][reason]=st["numpy_declined"].get(reason,0)+1
                continue
            t=time.perf_counter()
            i,j,s=numpy_neighbor_arrays(atoms.positions,atoms.cell.array,atoms.pbc,radius)
            st["seconds_numpy"]+=time.perf_counter()-t
            np_rows=edge_rows(np.stack((i,j)),s)
            st["edges_numpy"]+=int(np_rows.shape[0])
            st["numpy_covered"]+=1
            if np_rows.shape!=ase_rows.shape or not np.array_equal(np_rows,ase_rows):
                st["mismatched_frames"].append(index)
        mismatched+=len(st["mismatched_frames"]); covered+=st["numpy_covered"]; frames+=st["frames"]
        st["mismatched_frames"]=st["mismatched_frames"][:50]
        report["per_split"][name]=st
    report.update({"frames":frames,"numpy_covered_frames":covered,"mismatched_frames_total":mismatched})
    if mismatched:
        report["verdict"]="FAIL"; code=1
    elif covered==0:
        report["verdict"]="VACUOUS_numpy_declined_every_frame"; code=2
    else:
        report["verdict"]="PASS" if covered==frames else "PASS_on_covered_frames_only"; code=0
    return report,code


# ---------------------------------------------------------------- eval-ckpt

def _per_frame_predictions(model, cache, device):
    torch=_torch()
    from src.apuf_invariant import energy_force_stress
    out=[]
    for item in cache:
        with torch.enable_grad():
            energy,force,stress=energy_force_stress(
                model,item["z"],item["pos"],item["cell"],create_graph=False,pbc=item["pbc"],
                compute_stress=item["stress"] is not None,image_shifts=item["image_shifts"],
                edge_index=item["edge_index"],edge_shifts=item["edge_shifts"])
        out.append({
            "energy_per_atom":float(energy.detach().item())/item["natoms"],
            "force":force.detach().double().cpu().numpy(),
            "stress":None if stress is None else stress.detach().double().cpu().numpy(),
            "label_energy_per_atom":float(item["energy"].item())/item["natoms"],
            "label_force":item["force"].double().cpu().numpy(),
            "label_stress":None if item["stress"] is None else item["stress"].double().cpu().numpy(),
            "edges":None if item["edge_index"] is None else int(item["edge_index"].shape[1]),
        })
    return out


def _aggregate(preds):
    """Same reductions as train_apuf.evaluate (sum of |err| / count)."""
    e=np.mean([abs(p["energy_per_atom"]-p["label_energy_per_atom"]) for p in preds])
    f_sum=sum(np.abs(p["force"]-p["label_force"]).sum() for p in preds)
    f_n=sum(p["label_force"].size for p in preds)
    s=[(np.abs(p["stress"]-p["label_stress"]).sum(),p["label_stress"].size)
       for p in preds if p["stress"] is not None and p["label_stress"] is not None]
    return {"energy_mae_eV_atom":float(e),"force_mae_eV_A":float(f_sum/max(f_n,1)),
            "stress_mae_eV_A3":float(sum(a for a,_ in s)/sum(b for _,b in s)) if s else None,
            "edges":int(sum(p["edges"] or 0 for p in preds))}


def _max_abs(a, b, key):
    worst=0.0; worst_frame=None; violations=[]
    for index,(pa,pb) in enumerate(zip(a,b)):
        x,y=pa[key],pb[key]
        if x is None or y is None:
            continue
        diff=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        if diff>worst:
            worst,worst_frame=diff,index
    return worst,worst_frame


def _violations(a, b, key, atol, rtol):
    bad=[]
    for index,(pa,pb) in enumerate(zip(a,b)):
        x,y=pa[key],pb[key]
        if x is None or y is None:
            continue
        x=np.asarray(x); y=np.asarray(y)
        excess=np.abs(x-y)-(atol+rtol*np.abs(y))
        if np.any(excess>0):
            bad.append({"frame":index,"max_abs_diff":float(np.max(np.abs(x-y)))})
    return bad


def cmd_eval_ckpt(args):
    from train_apuf import make_cache
    device=_device(args.device)
    tf32=_configure_tf32(device,args.tf32)
    model,source=_model_from_args(args,device)
    args.cutoff_for_fixture=model.cutoff
    groups,fixture_info=_structures(args)
    configs=_configs(args)
    report={"command":"eval-ckpt","device":str(device),**tf32,"model":source,
            "configs":configs,"fixture":fixture_info,"groups":{}}
    code=0
    for name,atoms_list in groups:
        preds=[]
        for cfg in configs:
            cache=make_cache(atoms_list,device,model.cutoff,neighbor_backend="sparse",
                             neighbor_skin=cfg["skin"],neighbor_builder=cfg["builder"])
            preds.append(_per_frame_predictions(model,cache,device))
        group={"frames":len(atoms_list),"metrics":[_aggregate(p) for p in preds],"comparisons":[]}
        # Repeat-run scatter: configs identical to config 0.
        repeats=[k for k in range(1,len(configs)) if configs[k]==configs[0]]
        scatter={key:max([_max_abs(preds[0],preds[k],key)[0] for k in repeats] or [0.0])
                 for key in EVAL_ATOL}
        atol={key:max(EVAL_ATOL[key],2.0*scatter[key]) for key in EVAL_ATOL}
        group["repeat_scatter"]=scatter; group["effective_atol"]=atol; group["rtol"]=EVAL_RTOL
        for k in range(1,len(configs)):
            comp={"config":k,"vs":0}
            failed=False
            for key in EVAL_ATOL:
                worst,frame=_max_abs(preds[0],preds[k],key)
                bad=_violations(preds[k],preds[0],key,atol[key],EVAL_RTOL)
                comp[key]={"max_abs_diff":worst,"worst_frame":frame,"violating_frames":len(bad)}
                if args.per_frame:
                    comp[key]["violations"]=bad[:20]
                failed=failed or bool(bad)
            comp["verdict"]="FAIL" if failed else "PASS"
            code=max(code,1 if failed else 0)
            group["comparisons"].append(comp)
        report["groups"][name]=group
    report["verdict"]=("n/a_single_config" if len(configs)==1 else ("FAIL" if code else "PASS"))
    return report,code


# -------------------------------------------------------------- grad-parity

def cmd_grad_parity(args):
    torch=_torch()
    from train_apuf import make_cache, training_sample_loss, build_arg_parser
    device=_device(args.device)
    tf32=_configure_tf32(device,args.tf32)
    model,source=_model_from_args(args,device)
    model.train()
    args.cutoff_for_fixture=model.cutoff
    if not args.fixture and (not args.split or len(args.split)!=1):
        raise SystemExit("grad-parity needs exactly one --split, or --fixture straddle")
    groups,fixture_info=_structures(args)
    name,atoms_list=groups[0]
    atoms_list=atoms_list[args.first_index:args.first_index+args.batch]
    if not atoms_list:
        raise SystemExit("empty batch")
    defaults=build_arg_parser().parse_args([])
    lam_e=defaults.lambda_energy if args.lambda_energy is None else args.lambda_energy
    lam_f=defaults.lambda_force if args.lambda_force is None else args.lambda_force
    lam_s=defaults.lambda_stress if args.lambda_stress is None else args.lambda_stress
    spb=(defaults.batch_size if defaults.stress_per_batch is None else defaults.stress_per_batch) \
        if args.stress_per_batch is None else args.stress_per_batch
    stress_unit=defaults.stress_loss_unit if args.stress_loss_unit is None else args.stress_loss_unit
    configs=_configs(args)
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    grads=[]; losses=[]; edges=[]
    for cfg in configs:
        cache=make_cache(atoms_list,device,model.cutoff,neighbor_backend="sparse",
                         neighbor_skin=cfg["skin"],neighbor_builder=cfg["builder"])
        edges.append(int(sum(item["edge_index"].shape[1] for item in cache)))
        model.zero_grad(set_to_none=True)
        # Same selection as the training loop: first stress-labelled items in batch order.
        stress_selected=[k for k,item in enumerate(cache) if item["stress"] is not None][:spb]
        total=0.0
        for k,item in enumerate(cache):
            loss,_le,_lf,_ls=training_sample_loss(
                model,item,k in stress_selected,len(cache),len(stress_selected),
                lam_e,lam_f,lam_s,stress_unit)
            loss.backward()
            total+=float(loss.detach().item())
        _sync(device)
        grads.append({n:(p.grad.detach().double().cpu().numpy().copy() if p.grad is not None else None)
                      for n,p in params})
        losses.append(total)
    report={"command":"grad-parity","device":str(device),**tf32,"model":source,"group":name,
             "frames":len(atoms_list),"configs":configs,"edges":edges,"losses":losses,
            "lambda_energy":lam_e,"lambda_force":lam_f,"lambda_stress":lam_s,
            "stress_per_batch":spb,"stress_loss_unit":stress_unit,
            "rtol":GRAD_RTOL,"atol":GRAD_ATOL,"fixture":fixture_info,"comparisons":[]}
    code=0
    for k in range(1,len(configs)):
        worst=0.0; worst_param=None; failing=[]
        for n,_p in params:
            a,b=grads[k][n],grads[0][n]
            if a is None and b is None:
                continue
            a=np.zeros_like(b) if a is None else a
            b=np.zeros_like(a) if b is None else b
            diff=np.abs(a-b)
            m=float(diff.max()) if diff.size else 0.0
            if m>worst:
                worst,worst_param=m,n
            if np.any(diff>GRAD_ATOL+GRAD_RTOL*np.abs(b)):
                failing.append(n)
        verdict="FAIL" if failing else "PASS"
        code=max(code,1 if failing else 0)
        report["comparisons"].append({"config":k,"vs":0,"max_abs_grad_diff":worst,
                                      "worst_parameter":worst_param,"failing_parameters":failing,
                                      "loss_diff":losses[k]-losses[0],"verdict":verdict})
    report["verdict"]=("n/a_single_config" if len(configs)==1 else ("FAIL" if code else "PASS"))
    return report,code


# --------------------------------------------------------------------- main

def build_parser():
    from train_apuf import TRAINING_NEIGHBOR_SKIN
    ap=argparse.ArgumentParser(description="APUF v0.7.1 graph/cache diagnostics")
    sub=ap.add_subparsers(dest="command",required=True)

    def common(p):
        p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
        p.add_argument("--tf32",choices=["trainer","on","off"],default="trainer",
                       help="trainer = mirror train_apuf.py (TF32 off by default in v0.7.2)")
        p.add_argument("--json-out",default=None)

    p=sub.add_parser("profile-cache"); common(p)
    p.add_argument("--split-dir",required=True)
    p.add_argument("--cutoff",type=float,required=True)
    p.add_argument("--skin",type=float,required=True)
    p.add_argument("--builder",choices=["ase","numpy"],default="ase")

    p=sub.add_parser("graph-parity"); common(p)
    p.add_argument("--split-dir",required=True)
    p.add_argument("--cutoff",type=float,required=True)
    p.add_argument("--skin",type=float,required=True)

    for cmd in ("eval-ckpt","grad-parity"):
        p=sub.add_parser(cmd); common(p)
        src=p.add_mutually_exclusive_group(required=True)
        src.add_argument("--ckpt")
        src.add_argument("--random-init-seed",type=int)
        p.add_argument("--cutoff",type=float,default=5.0,
                       help="model cutoff for --random-init-seed (a checkpoint carries its own)")
        p.add_argument("--split-dir",default=None)
        p.add_argument("--split",action="append",choices=list(SPLITS),
                       help="repeatable; test is evaluated only when named here")
        p.add_argument("--first",type=int,default=None,help="first N train frames (as --max-train)")
        p.add_argument("--fixture",choices=["straddle"],default=None)
        p.add_argument("--skins",type=float,nargs="+",default=[TRAINING_NEIGHBOR_SKIN])
        p.add_argument("--builders",choices=["ase","numpy"],nargs="+",default=["ase"])
        if cmd=="eval-ckpt":
            p.add_argument("--per-frame",action="store_true",help="list violating frames")
        else:
            p.add_argument("--batch",type=int,default=8)
            p.add_argument("--first-index",type=int,default=0)
            p.add_argument("--lambda-energy",type=float,default=None)
            p.add_argument("--lambda-force",type=float,default=None)
            p.add_argument("--lambda-stress",type=float,default=None)
            p.add_argument("--stress-loss-unit",choices=["eV_A3","GPa"],default=None)
            p.add_argument("--stress-per-batch",type=int,default=None)
    return ap


def main(argv=None):
    ap=build_parser()
    args=ap.parse_args(argv)
    if args.command in ("eval-ckpt","grad-parity"):
        if args.fixture and args.split:
            ap.error("--fixture and --split are mutually exclusive")
        if args.split and not args.split_dir:
            ap.error("--split needs --split-dir")
    handler={"profile-cache":cmd_profile_cache,"graph-parity":cmd_graph_parity,
             "eval-ckpt":cmd_eval_ckpt,"grad-parity":cmd_grad_parity}[args.command]
    report,code=handler(args)
    text=json.dumps(report,indent=2,default=str)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text+"\n",encoding="utf-8")
    return code


if __name__=="__main__":
    raise SystemExit(main())
