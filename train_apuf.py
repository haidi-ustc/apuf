"""APUF-Invariant training: shuffled coverage, epoch-only logs, cached tensors and balanced task sampling."""
from __future__ import annotations
import argparse, json, random, time, csv
import subprocess
from pathlib import Path
import numpy as np
import torch

GPA_PER_EV_A3 = 160.21766208  # 1 eV/A^3 in GPa
from src.apuf_invariant import (APUFInvariant, VOLUME_GUARDS, energy_force_stress,
                                energy_force_stress_batch, host_volume_ok)
from src.data_pipeline import _sha256, load_ase_atoms, prepare_dataset
from src import volume_basis
from tools.provenance import run_provenance

DEFAULT_TENSOR_CACHE_DIR = str(Path(__file__).resolve().parent/"results"/"tensor_cache")
DEFAULT_ENVELOPE_DECAY = 2.0  # APUFInvariant(decay=2.0); every checkpoint before s24 used it


def code_version():
    try:
        return (Path(__file__).resolve().parent/"VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return None


def git_identity(directory):
    """Git discovers the enclosing repository, including the host repo of a vendored APUF."""
    def read_git(*args):
        try:
            return subprocess.check_output(
                ["git", "--no-optional-locks", *args], cwd=directory,
                stderr=subprocess.DEVNULL, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = read_git("rev-parse", "--verify", "HEAD")
    status = read_git("status", "--porcelain")
    return {"commit": commit.decode("ascii") if commit else "unknown",
            "dirty": bool(status) if status is not None else "unknown"}


def file_identity(filename):
    if filename is None:
        return None
    path = Path(filename).absolute()
    try:
        digest = _sha256(path)
    except OSError:
        digest = "unknown"
    return {"path": str(path), "sha256": digest}


def checkpoint_provenance(args, git, model):
    parameter = next(model.parameters())
    return {
        "git": git, "package_version": code_version() or "unknown", "seed": args.seed,
        "neighbor_skin_A": args.neighbor_skin, "neighbor_backend": args.neighbor_backend,
        "neighbor_builder": args.neighbor_builder,
        "loss": {"lambda_energy": args.lambda_energy, "lambda_force": args.lambda_force,
                 "lambda_stress": args.lambda_stress, "stress_loss_unit": args.stress_loss_unit,
                 "stress_per_batch": args.stress_per_batch},
        "volume_guard": getattr(args, "volume_guard", "sync"),
        "envelope_decay_A": getattr(args, "envelope_decay", DEFAULT_ENVELOPE_DECAY),
        "volume_basis": {"basis": getattr(model, "volume_basis", "off"),
                         "v0_A3_per_atom": getattr(model, "volume_basis_v0", None),
                         "v0_source": getattr(args, "volume_basis_v0_source", None),
                         "terms": list(getattr(model, "volume_terms", ())),
                         "pressure_per_unit_weight": volume_basis.describe(getattr(model, "volume_basis", "off")),
                         "functional_form": volume_basis.FORM},
        "precision": {"dtype": str(parameter.dtype), "device": str(parameter.device),
                      "tf32_requested": args.tf32,
                      "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                      "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32},
        "split": {name: file_identity(getattr(args, name)) for name in ("train", "valid", "test")},
        "max_train": args.max_train,
        "selection": {"split": "valid", "rule": "first minimum mean of scaled available MAEs",
                      "score_energy_scale": args.score_energy_scale,
                      "score_force_scale": args.score_force_scale,
                      "score_stress_scale": args.score_stress_scale, "stress_unit": "eV_A3",
                      "stress_aggregation": "all nine tensor entries"},
    }


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("expected checkpoint payload to be a dict, got " + type(checkpoint).__name__)
    checkpoint.setdefault("provenance", None)
    return checkpoint


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_stress(atoms):
    try:
        value=np.asarray(atoms.get_stress(voigt=False),dtype=np.float32)
        if value.shape==(3,3) and np.isfinite(value).all():
            return value
    except Exception:
        pass
    return None


def get_labels(atoms):
    energy=float(atoms.get_potential_energy())
    forces=np.asarray(atoms.get_forces(apply_constraint=False),dtype=np.float32)
    if forces.shape!=(len(atoms),3) or not np.isfinite(forces).all():
        raise ValueError("invalid force labels")
    return energy,forces,get_stress(atoms)


def make_cache(structures, device, cutoff, image_range=1, neighbor_backend="sparse", neighbor_skin=0.5,
               neighbor_builder="ase", stats=None, timings=None):
    """Cache labels, geometry and either a sparse edge list or dense image shifts.

    stats (optional dict) accumulates edges, frames, atoms, the builder that
    actually ran per frame, and frames whose skin was raised by the float32
    precision guard. timings (optional dict) accumulates per-phase seconds,
    with a CUDA synchronize at each phase boundary; leave it None in training.
    """
    from src.neighbors import build_neighbor_graph_with_info, precision_safe_skin
    def tick():
        if timings is not None and device.type=="cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()
    def add(key,start):
        if timings is not None:
            timings[key]=timings.get(key,0.0)+tick()-start
    if stats is not None:
        for key in ("frames","atoms","edges","builder_ase","builder_numpy","skin_escalated"):
            stats.setdefault(key,0)
    cache=[]
    for atoms in structures:
        t=tick()
        energy,forces,stress=get_labels(atoms)
        add("labels",t)
        pbc_tuple=tuple(bool(x) for x in atoms.pbc)
        t=tick()
        if neighbor_backend == "sparse":
            # Only the actual nearby directed edges; no dense periodic image grid.
            skin_used,escalated=precision_safe_skin(atoms.positions,atoms.cell.array,atoms.pbc,
                                                    cutoff,neighbor_skin)
            edge_index,edge_shifts,used=build_neighbor_graph_with_info(
                atoms,cutoff,skin_used,neighbor_builder)
            edge_shifts=edge_shifts.to(dtype=torch.float32)
            integer_shifts=np.zeros((0,3),dtype=np.float32)
            if stats is not None:
                stats["edges"]+=int(edge_index.shape[1])
                stats["builder_"+used]+=1
                stats["skin_escalated"]+=int(escalated)
        elif neighbor_backend == "dense":
            if any(pbc_tuple):
                periodic_rows=np.asarray(atoms.cell.array,dtype=np.float64)[np.asarray(pbc_tuple,dtype=bool)]
                min_sv=max(float(np.linalg.svd(periodic_rows,compute_uv=False)[-1]),1e-6)
                shell=max(int(image_range),int(np.ceil(float(cutoff)/min_sv)))
            else:
                shell=0
            from itertools import product
            shift_ranges=[range(-shell,shell+1) if pbc_tuple[k] else range(0,1) for k in range(3)]
            integer_shifts=np.asarray(list(product(*shift_ranges)),dtype=np.float32)
            edge_index = edge_shifts = None
        else:
            raise ValueError("neighbor_backend must be 'sparse' or 'dense'")
        add("graph",t)
        if stats is not None:
            stats["frames"]+=1
            stats["atoms"]+=len(atoms)
        t=tick()
        item={
            "z":torch.as_tensor(np.asarray(atoms.numbers,dtype=np.int64)),
            "pos":torch.as_tensor(np.asarray(atoms.positions,dtype=np.float32)),
            "cell":torch.as_tensor(np.asarray(atoms.cell.array,dtype=np.float32)),
            "pbc":pbc_tuple,
            "image_shifts":torch.as_tensor(integer_shifts,dtype=torch.float32),
            "edge_index":edge_index,
            "edge_shifts":edge_shifts,
            "energy":torch.tensor(energy,dtype=torch.float32),
            "force":torch.as_tensor(forces,dtype=torch.float32),
            "stress":None if stress is None else torch.as_tensor(stress,dtype=torch.float32),
            "natoms":len(atoms),
        }
        # Host-side stress volume guard (s24 I2, --volume-guard hostside): the predicate the
        # sync guard reads back from the device, evaluated once here on the CPU cell.
        item["volume_ok"]=host_volume_ok(item["cell"]) if any(pbc_tuple) else None
        add("tensors",t)
        _transfer_item(item,device,tick,add)
        cache.append(item)
    return cache


def _transfer_item(item, device, tick=time.perf_counter, add=lambda key,start: None):
    """Move one host item's tensors to `device` (pinned + non_blocking on CUDA), in place."""
    if device.type=="cuda":
        t=tick()
        for key,value in item.items():
            if isinstance(value,torch.Tensor):
                item[key]=value.pin_memory()
        add("pin",t)
        t=tick()
        for key,value in item.items():
            if isinstance(value,torch.Tensor):
                item[key]=value.to(device,non_blocking=True)
        add("transfer",t)
    else:
        t=tick()
        for key,value in item.items():
            if isinstance(value,torch.Tensor):
                item[key]=value.to(device)
        add("transfer",t)
    return item


def tensor_cache_code_sha256():
    """Digest of the code that builds cache items; any edit to it invalidates persisted caches."""
    import inspect
    from src import tensor_cache, neighbors, apuf_invariant
    parts={name:tensor_cache.sha256_text(inspect.getsource(fn)) for name,fn in (
        ("make_cache",make_cache),("get_labels",get_labels),("get_stress",get_stress),
        ("host_volume_ok",apuf_invariant.host_volume_ok),("load_ase_atoms",load_ase_atoms))}
    parts["src/neighbors.py"]=tensor_cache.sha256_file(neighbors.__file__)
    return parts


def tensor_cache_versions(numpy_version, ase_version, torch_version):
    """Library versions that shape the cached items. MatterSim matters because load_ase_atoms
    adapts geometry through its AtomsAdaptor when it is importable ("absent" otherwise)."""
    from importlib import metadata
    try:
        mattersim=metadata.version("mattersim")
    except metadata.PackageNotFoundError:
        mattersim="absent"
    return {"numpy":numpy_version,"ase":ase_version,"torch":torch_version,"mattersim":mattersim}


def cached_make_cache(structures, device, cutoff, *, split_path, frame_ids, cache_dir, use_cache=True,
                      image_range=1, neighbor_backend="sparse", neighbor_skin=0.5, neighbor_builder="ase",
                      stats=None, report=None):
    """make_cache with a persistent, content-addressed host-side store (s24 S1).

    The host items are exactly what make_cache builds on the CPU before transfer; a hit
    loads them (bit-identical tensors, same stats) and only pins/transfers. use_cache=False
    or split_path=None is the plain make_cache. `report` (dict) receives hit/miss, key,
    directory and seconds.
    """
    from src import tensor_cache
    import ase
    start=time.perf_counter()
    kwargs=dict(image_range=image_range,neighbor_backend=neighbor_backend,neighbor_skin=neighbor_skin,
                neighbor_builder=neighbor_builder)
    if not use_cache or split_path is None:
        cache=make_cache(structures,device,cutoff,stats=stats,**kwargs)
        if report is not None:
            report.update(enabled=False,seconds=time.perf_counter()-start)
        return cache
    if len(frame_ids)!=len(structures):
        raise ValueError("frame_ids must name every structure being cached")
    inputs=tensor_cache.key_inputs(
        split_path,frame_ids,cutoff=cutoff,neighbor_skin=neighbor_skin,neighbor_backend=neighbor_backend,
        neighbor_builder=neighbor_builder,image_range=image_range,dtype="float32",
        code_sha256=tensor_cache_code_sha256(),
        versions=tensor_cache_versions(np.__version__,ase.__version__,torch.__version__))
    key,directory=tensor_cache.lookup(cache_dir,inputs)
    if directory is not None:
        payload=tensor_cache.load(directory)
        host_items,host_stats=payload["items"],payload["stats"]
        hit=True
    else:
        host_stats={}
        host_items=make_cache(structures,torch.device("cpu"),cutoff,stats=host_stats,**kwargs)
        directory=tensor_cache.save(cache_dir,inputs,{"items":host_items,"stats":host_stats},
                                    time.perf_counter()-start)
        hit=False
    if stats is not None:
        for k,v in host_stats.items():
            stats[k]=stats.get(k,0)+v
    cache=[_transfer_item(dict(item),device) for item in host_items] if device.type!="cpu" else host_items
    if report is not None:
        report.update(enabled=True,hit=hit,key=key,directory=str(directory),frames=len(cache),
                      seconds=time.perf_counter()-start)
    return cache


def fit_elemental_reference(model, structures, device):
    """Fit E_ref ~= sum_Z n_Z * mu_Z by least squares on training structures."""
    elements=np.unique(np.concatenate([np.asarray(a.numbers,dtype=np.int64) for a in structures]))
    counts=np.zeros((len(structures),len(elements)),dtype=np.float64)
    energies=np.zeros(len(structures),dtype=np.float64)
    for i,atoms in enumerate(structures):
        numbers=np.asarray(atoms.numbers,dtype=np.int64)
        counts[i]=[(numbers==z).sum() for z in elements]
        energies[i]=float(atoms.get_potential_energy())
    coefficients=np.linalg.lstsq(counts,energies,rcond=None)[0]
    baseline=np.zeros(model.max_z+1,dtype=np.float32)
    baseline[elements]=coefficients.astype(np.float32)
    with torch.no_grad():
        model.atomic_energy.copy_(torch.as_tensor(baseline,device=device))
    return {str(int(z)):float(baseline[z]) for z in elements}


def stress_residual_for_loss(prediction, target, unit="eV_A3"):
    """Return stress residual in the optimization unit; metrics remain in eV/A^3."""
    residual = prediction - target
    if unit == "GPa":
        return residual * GPA_PER_EV_A3
    if unit == "eV_A3":
        return residual
    raise ValueError(f"unsupported stress_loss_unit={unit!r}")


def sample_criterion(energy, force, stress, item, do_stress, batch_n, stress_n,
                     lambda_energy, lambda_force, lambda_stress, stress_loss_unit="eV_A3"):
    """APUF's training criterion for one structure, in prediction space.

    energy is the total energy (eV), force [N,3] (eV/A), stress [3,3] (eV/A^3) or None;
    item supplies the labels and natoms. Summed over a batch this is exactly
    tools/reference_loss.py (stage s24 I3; tests/test_reference_loss_conformance.py).
    Returns (loss, le, lf, ls) with ls None when no stress term was added.
    """
    le=(energy/item["natoms"]-item["energy"]/item["natoms"]).square()
    lf=(force-item["force"]).square().mean()
    loss=(lambda_energy*le+lambda_force*lf)/batch_n
    ls=None
    if do_stress and stress is not None and item["stress"] is not None:
        stress_residual = stress_residual_for_loss(stress, item["stress"], stress_loss_unit)
        ls=stress_residual.square().mean()
        # Metrics remain in eV/A^3; only the optimization residual is converted.
        loss=loss+lambda_stress*ls/max(1,stress_n)
    return loss,le,lf,ls


def training_sample_loss(model, item, do_stress, batch_n, stress_n,
                         lambda_energy, lambda_force, lambda_stress,
                         stress_loss_unit="eV_A3", volume_guard="sync", phase=None, outputs=None):
    """Loss of one structure exactly as the training loop accumulates it.

    Returns (loss, le, lf, ls) with ls None when no stress term was added.
    The caller calls loss.backward(); tools/diagnose_v071.py grad-parity uses
    this same function so its parameter gradients are the training gradients.
    outputs (replay tracing only): a list that receives (energy, force, stress).
    """
    energy,force,stress=energy_force_stress(
        model,item["z"],item["pos"],item["cell"],create_graph=True,
        pbc=item["pbc"],compute_stress=do_stress,image_shifts=item["image_shifts"],
        edge_index=item["edge_index"],edge_shifts=item["edge_shifts"],
        volume_guard=volume_guard,volume_ok=item.get("volume_ok"),phase=phase
    )
    if outputs is not None:
        outputs.append((energy,force,stress))
    return sample_criterion(energy,force,stress,item,do_stress,batch_n,stress_n,
                            lambda_energy,lambda_force,lambda_stress,stress_loss_unit)


def _no_phase(name):
    from contextlib import nullcontext
    return nullcontext()


def batched_update_supported(args, items):
    return bool(getattr(args,"batch_frames",False)) and all(it["edge_index"] is not None for it in items)


def _trace_frame(trace, energy, force, stress, loss, le, lf, ls):
    trace.setdefault("frames",[]).append({
        "energy":energy.detach().clone(),"force":force.detach().clone(),
        "stress":None if stress is None else stress.detach().clone(),
        "loss":loss.detach().clone(),"le":le.detach().clone(),"lf":lf.detach().clone(),
        "ls":None if ls is None else ls.detach().clone()})


def optimizer_update(model, opt, train_cache, batch_indices, args, device, phase=None, trace=None):
    """One optimizer update over batch_indices (gradient accumulation, clip, step).

    The body of the v0.7.2 training loop, factored out unchanged so that
    tools/profile_step.py and tools/sync_census.py time and census the real update.
    phase (profiling only) wraps "loss_backward" and "clip_and_optimizer" and is passed
    down to energy_force_stress. Returns the detached batch statistics.

    With args.batch_frames (s24 S3, sparse backend) the B frames go through one batched
    forward/derivative call (energy_force_stress_batch), the B per-frame losses are formed
    by the same sample_criterion and summed, and one backward runs. Per-frame energies,
    forces, stresses and losses have the same definition as in the loop.
    trace (replay gate only) receives per-frame outputs/losses, the pre-clip gradients
    and the pre-clip norm; it does not change any value.
    """
    span=_no_phase if phase is None else phase
    volume_guard=getattr(args,"volume_guard","sync")
    batch_n=len(batch_indices)
    # Select stress-labelled structures independently of energy/force order.
    stress_candidates=[ix for ix in batch_indices if train_cache[ix]["stress"] is not None]
    stress_selected=set(stress_candidates[:args.stress_per_batch])
    opt.zero_grad(set_to_none=True)
    batch_loss_value=torch.zeros((),device=device)
    batch_e_value=torch.zeros((),device=device)
    batch_f_value=torch.zeros((),device=device)
    batch_s_values=[]
    stress_samples=0

    items=[train_cache[ix] for ix in batch_indices]
    if batched_update_supported(args,items):
        flags=[ix in stress_selected for ix in batch_indices]
        energies,forces,stresses=energy_force_stress_batch(
            model,items,flags,create_graph=True,volume_guard=volume_guard,phase=phase)
        total=None
        for k,item in enumerate(items):
            loss,le,lf,ls=sample_criterion(
                energies[k],forces[k],stresses[k] if flags[k] else None,item,flags[k],batch_n,
                len(stress_selected),args.lambda_energy,args.lambda_force,args.lambda_stress,
                args.stress_loss_unit)
            if trace is not None:
                _trace_frame(trace,energies[k],forces[k],stresses[k] if flags[k] else None,loss,le,lf,ls)
            if ls is not None:
                stress_samples+=1
                batch_s_values.append(ls.detach())
            total=loss if total is None else total+loss
            batch_loss_value=batch_loss_value+loss.detach()
            batch_e_value=batch_e_value+le.detach()/batch_n
            batch_f_value=batch_f_value+lf.detach()/batch_n
        with span("loss_backward"):
            total.backward()
    else:
        for ix in batch_indices:
            item=train_cache[ix]
            do_stress=ix in stress_selected
            captured=[] if trace is not None else None
            loss,le,lf,ls=training_sample_loss(
                model,item,do_stress,batch_n,len(stress_selected),
                args.lambda_energy,args.lambda_force,args.lambda_stress,
                args.stress_loss_unit,volume_guard=volume_guard,phase=phase,outputs=captured)
            if trace is not None:
                _trace_frame(trace,*captured[0],loss,le,lf,ls)
            if ls is not None:
                stress_samples+=1
                batch_s_values.append(ls.detach())
            with span("loss_backward"):
                loss.backward()
            batch_loss_value=batch_loss_value+loss.detach()
            batch_e_value=batch_e_value+le.detach()/batch_n
            batch_f_value=batch_f_value+lf.detach()/batch_n

    if trace is not None:
        trace["grad_pre_clip"]=[None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]
        trace["batched"]=batched_update_supported(args,items)
    with span("clip_and_optimizer"):
        if args.grad_clip>0:
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
        else:
            grad_norm=torch.linalg.vector_norm(torch.stack([
                p.grad.detach().norm() for p in model.parameters() if p.grad is not None
            ])) if any(p.grad is not None for p in model.parameters()) else torch.zeros((),device=device)
        opt.step()
    return {"loss":batch_loss_value,"energy":batch_e_value,"force":batch_f_value,
            "stress_values":batch_s_values,"grad_norm":grad_norm.detach(),
            "stress_samples":stress_samples,"frames":batch_n}


def evaluate(model, cache, device, include_symmetric_stress=False, volume_guard="sync",
             stress_components=False):
    """Aggregate errors on device and synchronize only once per split.

    stress_components (s24 V2): also keep each frame's signed 3x3 stress residual (on device,
    one copy to host at the end) and add metrics["stress_components"]
    (tools/stress_components.py: hydrostatic/deviatoric and diagonal/off-diagonal splits,
    top-1 %/5 % squared-error concentration, correlation with |label|)."""
    e_sum=torch.zeros((),device=device)
    f_sum=torch.zeros((),device=device)
    s_sum=torch.zeros((),device=device)
    if include_symmetric_stress:
        six_sum = torch.zeros((), device=device, dtype=torch.float64)
        row, col = torch.triu_indices(3, 3, device=device)
    e_count=f_count=s_count=0
    residuals=[]; labels=[]; frame_meta=[]
    model.eval()
    for item in cache:
        with torch.enable_grad():
            energy,force,stress=energy_force_stress(
                model,item["z"],item["pos"],item["cell"],
                create_graph=False,pbc=item["pbc"],compute_stress=item["stress"] is not None,
                image_shifts=item["image_shifts"],
                edge_index=item["edge_index"],edge_shifts=item["edge_shifts"],
                volume_guard=volume_guard,volume_ok=item.get("volume_ok")
            )
        e_sum=e_sum+(energy.detach()/item["natoms"]-item["energy"]/item["natoms"]).abs()
        f_sum=f_sum+(force.detach()-item["force"]).abs().sum()
        e_count+=1
        f_count+=item["force"].numel()
        if item["stress"] is not None and stress is not None:
            if stress_components:
                residuals.append(stress.detach()-item["stress"]); labels.append(item["stress"])
                frame_meta.append((item["natoms"],item["cell"]))
            error = (stress.detach()-item["stress"]).abs()
            s_sum=s_sum+error.sum()
            s_count+=item["stress"].numel()
            if include_symmetric_stress:
                six_sum = six_sum + error[row, col].sum(dtype=torch.float64)
    sync(device)
    metrics = {
        "energy_mae_eV_atom":float((e_sum/max(e_count,1)).item()),
        "force_mae_eV_A":float((f_sum/max(f_count,1)).item()),
        "stress_mae_eV_A3":float((s_sum/max(s_count,1)).item()) if s_count else None,
        "stress_mae_GPa":float((s_sum/max(s_count,1)).item())*GPA_PER_EV_A3 if s_count else None,
    }
    if include_symmetric_stress:
        metrics["stress_mae_six_eV_A3"] = six_sum.item() / (6 * (s_count // 9)) if s_count else None
    if stress_components:
        from tools.stress_components import stress_component_report
        if residuals:
            r=torch.stack(residuals).double().cpu().tolist()
            lab=torch.stack(labels).double().cpu().tolist()
            vols=torch.stack([cell.double() for _,cell in frame_meta]).cpu().det().abs().tolist()
            metrics["stress_components"]=stress_component_report(
                r,lab,volumes=vols,natoms=[n for n,_ in frame_meta])
        else:
            metrics["stress_components"]=None
    return metrics


class CoverageShuffle:
    """Shuffled cycle sampler: no replacement until every train frame was visited."""
    def __init__(self,n,seed):
        self.n=n
        self.rng=random.Random(seed)
        self.order=list(range(n))
        self.rng.shuffle(self.order)
        self.cursor=0
        self.cycles=0

    def take(self,count):
        if count<=0 or count>self.n:
            count=self.n
        result=[]
        while len(result)<count:
            remaining=self.n-self.cursor
            take=min(count-len(result),remaining)
            result.extend(self.order[self.cursor:self.cursor+take])
            self.cursor+=take
            if self.cursor>=self.n:
                self.order=list(range(self.n))
                self.rng.shuffle(self.order)
                self.cursor=0
                self.cycles+=1
        # Shuffle within this epoch while preserving no-replacement selection.
        self.rng.shuffle(result)
        return result


TRAINING_NEIGHBOR_SKIN=1e-3

# torch.nn.utils.clip_grad_norm_ scales by min(1, max_norm/(total_norm+1e-6)).
CLIP_NORM_EPS=1e-6


def clip_statistics(pre_clip_norms, clip):
    """Observational summary of one epoch's optimizer updates (no effect on training).

    pre_clip_norms are the total gradient norms returned by clip_grad_norm_
    (i.e. before scaling); clip is --grad-clip (0 = disabled). The multiplier is
    the factor clip_grad_norm_ actually applied, min(1, clip/(norm+1e-6)); an
    update counts as clipped when that multiplier is below one.
    """
    values=np.asarray(pre_clip_norms,dtype=np.float64).reshape(-1)
    if values.size==0:
        return {"grad_clip_value":float(clip),"grad_norm_updates":0}
    if clip>0:
        multiplier=np.minimum(1.0,float(clip)/(values+CLIP_NORM_EPS))
        fraction=float(np.mean(multiplier<1.0))
    else:
        multiplier=np.ones_like(values); fraction=None
    p50,p90,p99=np.percentile(values,[50,90,99])
    m50,m90,m99=np.percentile(multiplier,[50,90,99])
    return {
        "grad_clip_value":float(clip),"grad_norm_updates":int(values.size),
        "grad_clip_fraction":fraction,
        "grad_norm_pre_clip_p50":float(p50),"grad_norm_pre_clip_p90":float(p90),
        "grad_norm_pre_clip_p99":float(p99),"grad_norm_pre_clip_max":float(values.max()),
        "clip_multiplier_p50":float(m50),"clip_multiplier_p90":float(m90),
        "clip_multiplier_p99":float(m99),"clip_multiplier_min":float(multiplier.min()),
    }


def _volume_basis_arg(text):
    try:
        return volume_basis.normalize(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def build_arg_parser():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default=None)
    ap.add_argument("--train",default=None)
    ap.add_argument("--valid",default=None)
    ap.add_argument("--test",default=None)
    ap.add_argument("--split-dir",default="data/auto_split")
    ap.add_argument("--split-method",choices=["auto","sequential","random","stratified"],default="auto")
    ap.add_argument("--train-ratio",type=float,default=0.8)
    ap.add_argument("--valid-ratio",type=float,default=0.1)
    ap.add_argument("--test-ratio",type=float,default=0.1)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--no-mattersim-tools",action="store_true")
    ap.add_argument("--out",default="results/apuf_invariant.pt")
    ap.add_argument("--epochs",type=int,default=50)
    ap.add_argument("--lr",type=float,default=5e-4)
    ap.add_argument("--min-lr",type=float,default=5e-5)
    ap.add_argument("--scheduler-patience",type=int,default=3)
    ap.add_argument("--scheduler-factor",type=float,default=0.5)
    ap.add_argument("--hidden",type=int,default=64)
    ap.add_argument("--rank",type=int,default=8)
    ap.add_argument("--radial-channels",type=int,default=4)
    ap.add_argument("--cutoff",type=float,default=5.0)
    ap.add_argument("--envelope-decay",type=float,default=DEFAULT_ENVELOPE_DECAY,
                    help="decay length (A) in the pair envelope fc(r)*exp(-r/decay); cutoff, Gaussian "
                         "centres/widths and edges do not depend on it (s24 W2 arm a). "
                         "Saved in the checkpoint config as 'decay'.")
    ap.add_argument("--radial-scalars",dest="radial_scalars",action="store_true",default=True,
                    help="append K per-atom Gaussian radial densities to the radial readout "
                         "(default on since v0.6.7; flag kept so older command lines still work)")
    ap.add_argument("--no-radial-scalars",dest="radial_scalars",action="store_false",
                    help="opt out: reproduce the v0.6.5 model exactly")
    ap.add_argument("--no-radial-species",dest="radial_species",action="store_false",default=True,
                    help="disable species-conditioned radial shell features")
    ap.add_argument("--no-angular-quadrupole",dest="angular_quadrupole",action="store_false",default=True,
                    help="disable second-order traceless angular invariants")
    ap.add_argument("--angular-species-rank",type=int,default=4,
                    help="low rank for center-neighbor species-conditioned angular weights; 0 disables")
    ap.add_argument("--neighbor-backend",choices=["sparse","dense"],default="sparse")
    ap.add_argument("--neighbor-skin",type=float,default=TRAINING_NEIGHBOR_SKIN,
                    help="graph built to cutoff+skin (A). Training geometry is fixed, so edges "
                         "beyond the cutoff contribute exactly zero; the 1e-3 default is a float32 "
                         "margin, not a proof. Frames whose float32 error bound could consume "
                         "half of it are rebuilt with skin >= 0.5 (precision_safe_skin). "
                         "v0.7.0 used 0.5; CachedNeighborGraph (MD/inference) still does.")
    ap.add_argument("--neighbor-builder",choices=["ase","numpy"],default="ase",
                    help="sparse graph builder; numpy is exact image-shell enumeration and "
                         "falls back to ASE for non-periodic/degenerate cells or >2e6 candidates")
    ap.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    ap.add_argument("--volume-guard",choices=list(VOLUME_GUARDS),default="sync",
                    help="degenerate-cell check before stress = (1/V) dE/deps: sync reads V>1e-12 back "
                         "from the device per stressed frame (v0.7.2); hostside uses the same predicate "
                         "evaluated on the CPU cell at cache time; off skips it. E/F/S are identical.")
    ap.add_argument("--tf32",choices=["on","off"],default="off",
                    help="TF32 matmul mode; off is recommended for stress/strain parity")
    ap.add_argument("--grad-clip",type=float,default=10.0,
                    help="global gradient norm clip; 0 disables clipping")
    ap.add_argument("--clip-stats",choices=["on","off"],default="on",
                    help="log per-epoch pre-clip gradient-norm and clip-multiplier statistics "
                         "(observational only; off reproduces the v0.7.2 record layout)")
    ap.add_argument("--lambda-energy",type=float,default=1.0)
    ap.add_argument("--lambda-force",type=float,default=1.0)
    ap.add_argument("--lambda-stress",type=float,default=0.1)
    ap.add_argument("--stress-loss-unit",choices=["eV_A3","GPa"],default="GPa",
                    help="unit used only inside stress MSE; reported stress MAE stays eV/A^3")
    ap.add_argument("--stress-per-batch",type=int,default=None,
                    help="number of stress-labelled structures sampled per optimizer batch; default is the full batch")
    ap.add_argument("--max-train",type=int,default=0)
    ap.add_argument("--max-steps-per-epoch",type=int,default=1500,
                    help="structures sampled per epoch; 0 uses all training structures")
    ap.add_argument("--patience",type=int,default=10)
    ap.add_argument("--batch-size",type=int,default=32,
                    help="effective structures per optimizer update via gradient accumulation")
    ap.add_argument("--score-energy-scale",type=float,default=0.1)
    ap.add_argument("--score-force-scale",type=float,default=0.1)
    ap.add_argument("--score-stress-scale",type=float,default=0.02)
    ap.add_argument("--num-threads",type=int,default=0)
    ap.add_argument("--cache-dir",default=DEFAULT_TENSOR_CACHE_DIR,
                    help="persistent tensor cache (s24 S1): host-side make_cache items keyed by split file "
                         "path + SHA-256, frame ids, cutoff, skin, backend, builder, dtype and builder-code "
                         "digests; a hit loads bit-identical tensors")
    ap.add_argument("--no-cache",action="store_true",help="build tensors in memory, never read or write the cache")
    ap.add_argument("--batch-frames",dest="batch_frames",action="store_true",default=False,
                    help="(s24 S3) one batched forward/derivative/backward per optimizer update over the "
                         "disjoint union of the batch's frames (sparse backend only); off by default")
    ap.add_argument("--no-batch-frames",dest="batch_frames",action="store_false",
                    help="the per-structure loop of v0.7.2 (default)")
    ap.add_argument("--volume-basis",type=_volume_basis_arg,default="off",
                    help="(s24 V1) per-element energy sum_m w_em*m(v), v=V/N, fully periodic frames, "
                         "zero-initialised; monomials v=v/v0, v2=(v/v0)^2, inv=v0/v, ln=ln(v/v0). Presets: "
                         "audit=v,v2,ln (P = g + a*v - b/v, the audit's family), linear=v (P const), "
                         "inverse=inv (P ~ 1/v^2), linear_inverse=v,inv; or a comma list such as v,ln. "
                         "off (default) is the v0.7.2 model. See src/volume_basis.py")
    ap.add_argument("--volume-basis-v0",type=float,default=None,
                    help="reference volume per atom v0 (A^3/atom); default: mean V/N of the fully "
                         "periodic training frames")
    ap.add_argument("--stress-components",action="store_true",
                    help="(s24 V2) add the stress error decomposition (hydrostatic/deviatoric, "
                         "diagonal/off-diagonal, top-1%%/5%% concentration) to the test metrics")
    ap.add_argument("--no-shuffle",action="store_true")
    return ap


def main():
    ap=build_arg_parser()
    args=ap.parse_args()
    git = git_identity(Path(__file__).resolve().parent)
    if args.batch_size<1: ap.error("--batch-size must be >=1")
    if args.grad_clip<0: ap.error("--grad-clip must be >=0")
    if args.stress_per_batch is None:
        args.stress_per_batch=args.batch_size
    if args.stress_per_batch<0: ap.error("--stress-per-batch must be >=0")
    if not args.envelope_decay>0: ap.error("--envelope-decay must be > 0")
    if min(args.score_energy_scale,args.score_force_scale,args.score_stress_scale)<=0:
        ap.error("score scales must be positive")

    total_start=time.perf_counter()
    started=stamp()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    if args.num_threads>0: torch.set_num_threads(args.num_threads)
    device_name="cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device)
    if device_name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device=torch.device(device_name)
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=(args.tf32=="on")
        torch.backends.cudnn.allow_tf32=(args.tf32=="on")
        torch.cuda.reset_peak_memory_stats(device)

    print(f"[APUF] started={started} device={device} torch={torch.__version__} cuda={torch.version.cuda}",flush=True)
    if device.type=="cuda":
        props=torch.cuda.get_device_properties(device)
        print(f"[APUF] gpu={props.name} total_memory_mb={props.total_memory/1024**2:.1f}",flush=True)

    split_seconds=0.0
    if args.data:
        t=time.perf_counter()
        report=prepare_dataset(args.data,args.split_dir,
            (args.train_ratio,args.valid_ratio,args.test_ratio),
            args.split_method,args.seed,args.cutoff,use_mattersim=not args.no_mattersim_tools)
        args.train=str(Path(args.split_dir)/"train.extxyz")
        args.valid=str(Path(args.split_dir)/"valid.extxyz")
        args.test=str(Path(args.split_dir)/"test.extxyz")
        split_seconds=time.perf_counter()-t
        print(f"[DATA] split_method={report['split_method_used']} counts="+
              json.dumps({k:v['count'] for k,v in report['splits'].items()}),flush=True)

    t=time.perf_counter()
    train,loader_train=load_ase_atoms(args.train)
    valid,loader_valid=load_ase_atoms(args.valid)
    test,loader_test=load_ase_atoms(args.test) if args.test else ([],None)
    load_seconds=time.perf_counter()-t
    if args.max_train: train=train[:args.max_train]
    if not train or not valid: raise ValueError("train and validation splits must be non-empty")
    print(f"[DATA] train={len(train)} valid={len(valid)} test={len(test)} "
          f"load_seconds={load_seconds:.2f} split_seconds={split_seconds:.2f}",flush=True)

    t=time.perf_counter()
    split_stats={"train":{},"valid":{},"test":{}}
    cache_kwargs=dict(neighbor_backend=args.neighbor_backend,neighbor_skin=args.neighbor_skin,
                      neighbor_builder=args.neighbor_builder)
    cache_report={"train":{},"valid":{},"test":{}}

    def split_cache(name,structures):
        # frame ids: train may be truncated by --max-train (a prefix of the file).
        return cached_make_cache(structures,device,args.cutoff,split_path=getattr(args,name),
                                 frame_ids=list(range(len(structures))),cache_dir=args.cache_dir,
                                 use_cache=not args.no_cache,stats=split_stats[name],
                                 report=cache_report[name],**cache_kwargs)
    train_cache=split_cache("train",train)
    valid_cache=split_cache("valid",valid)
    test_cache=split_cache("test",test) if test else []
    cache_seconds=time.perf_counter()-t
    for name,rep_ in cache_report.items():
        if rep_:
            print(f"[CACHE] split={name} enabled={rep_['enabled']} hit={rep_.get('hit')} "
                  f"seconds={rep_['seconds']:.2f} key={rep_.get('key','-')[:16]}",flush=True)
    print(f"[DATA] tensor_cache_seconds={cache_seconds:.2f} cache_device={device} "
          f"(all three splits)",flush=True)
    if args.neighbor_backend=="sparse":
        edge_counts=[int(item["edge_index"].shape[1]) for item in train_cache]
        atom_counts=[int(item["natoms"]) for item in train_cache]
        total_edges=sum(edge_counts)
        total_atoms=sum(atom_counts)
        # total_edges/mean_* keys describe the train split only (as in v0.7.0);
        # edges_<split> gives the per-split counts.
        per_split=" ".join(f"edges_{name}={st.get('edges',0)} frames_{name}={st.get('frames',0)} "
                           f"degree_{name}={st.get('edges',0)/max(st.get('atoms',0),1):.2f}"
                           for name,st in split_stats.items())
        fallback=sum(st.get("builder_ase",0) for st in split_stats.values())
        escalated=sum(st.get("skin_escalated",0) for st in split_stats.values())
        print(f"[NEIGHBORS] backend=sparse builder={args.neighbor_builder} total_edges={total_edges} "
              f"mean_edges_per_structure={float(np.mean(edge_counts)):.1f} "
              f"mean_directed_degree={total_edges/max(total_atoms,1):.2f} "
              f"skin_A={args.neighbor_skin} {per_split} "
              f"ase_built_frames={fallback} skin_escalated_frames={escalated}",flush=True)
    else:
        print("[NEIGHBORS] backend=dense (reference implementation)",flush=True)

    max_z=max(int(a.numbers.max()) for a in train+valid+test)
    volume_v0=None
    if args.volume_basis!="off":
        for split_name,frames in (("train",train),("valid",valid),("test",test)):
            bad=volume_basis.nonpositive_volume_frames(
                (float(abs(np.linalg.det(a.cell.array))),len(a),tuple(bool(x) for x in a.pbc)) for a in frames)
            if bad:
                raise ValueError(f"--volume-basis {args.volume_basis}: {split_name} frames {bad[:10]} are fully "
                                 "periodic with non-positive volume per atom (1/v and ln v undefined)")
        if args.volume_basis_v0 is not None:
            volume_v0=float(args.volume_basis_v0); args.volume_basis_v0_source="--volume-basis-v0"
        else:
            volume_v0=volume_basis.reference_volume_per_atom(
                (float(abs(np.linalg.det(a.cell.array))),len(a),tuple(bool(x) for x in a.pbc)) for a in train)
            args.volume_basis_v0_source="mean V/N of fully periodic train frames"
    model=APUFInvariant(max_z=max(118,max_z),hidden=args.hidden,rank=args.rank,
                        radial_channels=args.radial_channels,cutoff=args.cutoff,
                        decay=args.envelope_decay,
                        radial_scalars=args.radial_scalars,radial_species=args.radial_species,
                        angular_quadrupole=args.angular_quadrupole,
                        angular_species_rank=args.angular_species_rank,
                        volume_basis=args.volume_basis,volume_basis_v0=volume_v0).to(device=device,dtype=torch.float32)
    print(f"[MODEL] parameters={sum(p.numel() for p in model.parameters())} hidden={args.hidden} "
          f"rank={args.rank} radial_channels={args.radial_channels} cutoff={args.cutoff} "
          f"envelope_decay={args.envelope_decay} "
          f"radial_scalars={args.radial_scalars} radial_species={args.radial_species} "
          f"angular_quadrupole={args.angular_quadrupole} angular_species_rank={args.angular_species_rank} "
          f"neighbor_backend={args.neighbor_backend}",flush=True)
    if args.volume_basis!="off":
        print(f"[MODEL] volume_basis={args.volume_basis} terms={','.join(model.volume_terms)} "
              f"pressure_per_unit_weight={volume_basis.describe(args.volume_basis)} "
              f"v0_A3_per_atom={volume_v0:.6g} ({args.volume_basis_v0_source}) "
              f"active_parameters_added={volume_basis.active_parameters(args.volume_basis,[int(z) for a in train for z in a.numbers])} "
              f"form: {volume_basis.FORM}",flush=True)
    elemental_reference=fit_elemental_reference(model,train,device)
    provenance = checkpoint_provenance(args, git, model)
    if args.data:
        provenance["split"].update(data=args.data, split_method=args.split_method,
                                   split_method_used=report["split_method_used"], split_seed=args.seed)
    print("[ENERGY_BASELINE] "+json.dumps(elemental_reference,ensure_ascii=False),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode="min",factor=args.scheduler_factor,patience=args.scheduler_patience,
        min_lr=args.min_lr
    )

    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    log_jsonl=Path(str(out)+".training.jsonl")
    log_csv=Path(str(out)+".training.csv")
    summary_path=out.parent/"training_timing.json"
    for path in (log_jsonl,log_csv):
        if path.exists(): path.unlink()

    if args.batch_frames:
        path="batched" if args.neighbor_backend=="sparse" else "loop (dense backend has no edge list)"
        print(f"[TRAIN] batch_frames=on update_path={path}",flush=True)
    sampler=CoverageShuffle(len(train),args.seed)
    best=float("inf"); best_epoch=0; stale=0
    epoch_rows=[]; epoch_times=[]; global_step=0
    steps_per_epoch=min(len(train),args.max_steps_per_epoch) if args.max_steps_per_epoch else len(train)
    print(f"[TRAIN] epochs={args.epochs} train={len(train)} sampled_per_epoch={steps_per_epoch} "
          f"effective_batch_size={args.batch_size} optimizer_updates={int(np.ceil(steps_per_epoch/args.batch_size))} "
          f"stress_per_batch={args.stress_per_batch} stress_loss_unit={args.stress_loss_unit} "
          f"lambda_E/F/S={args.lambda_energy}/{args.lambda_force}/{args.lambda_stress} "
          f"shuffle={not args.no_shuffle} grad_clip={args.grad_clip} clip_stats={args.clip_stats}"
          +(" clip_fields=grad_clip_fraction,grad_norm_pre_clip_p50/p90/p99/max,"
            "clip_multiplier_p50/p90/p99/min" if args.clip_stats=="on" else ""),flush=True)
    train_start=time.perf_counter()

    for epoch in range(1,args.epochs+1):
        epoch_start=time.perf_counter()
        model.train()
        if args.no_shuffle:
            indices=list(range(steps_per_epoch))
        elif steps_per_epoch==len(train):
            indices=list(range(len(train))); random.Random(args.seed+epoch).shuffle(indices)
        else:
            indices=sampler.take(steps_per_epoch)

        losses=[]; e_losses=[]; f_losses=[]; s_losses=[]
        optimizer_updates=0; grad_norms=[]; stress_sample_count=0
        if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)

        for batch_start in range(0,len(indices),args.batch_size):
            batch_indices=indices[batch_start:batch_start+args.batch_size]
            update=optimizer_update(model,opt,train_cache,batch_indices,args,device)
            stress_sample_count+=update["stress_samples"]
            global_step+=update["frames"]
            grad_norms.append(update["grad_norm"])
            optimizer_updates+=1
            losses.append(update["loss"].detach())
            e_losses.append(update["energy"].detach())
            f_losses.append(update["force"].detach())
            if update["stress_values"]:
                s_losses.append(torch.stack(update["stress_values"]).mean().detach())

        sync(device)
        train_seconds=time.perf_counter()-epoch_start
        valid_start=time.perf_counter()
        metrics=evaluate(model,valid_cache,device,volume_guard=args.volume_guard)
        sync(device)
        valid_seconds=time.perf_counter()-valid_start
        epoch_seconds=time.perf_counter()-epoch_start
        epoch_times.append(epoch_seconds)
        avg_epoch=float(np.mean(epoch_times))
        eta=avg_epoch*max(0,args.epochs-epoch)

        score=(
            metrics["energy_mae_eV_atom"]/args.score_energy_scale+
            metrics["force_mae_eV_A"]/args.score_force_scale+
            ((metrics["stress_mae_eV_A3"] or 0.0)/args.score_stress_scale
             if metrics["stress_mae_eV_A3"] is not None else 0.0)
        )/ (3.0 if metrics["stress_mae_eV_A3"] is not None else 2.0)
        scheduler.step(score)
        lr_now=float(opt.param_groups[0]["lr"])
        peak_mb=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None
        reserved_mb=torch.cuda.max_memory_reserved(device)/1024**2 if device.type=="cuda" else None
        rec={
            "timestamp":stamp(),"epoch":epoch,
            "train_loss":float(torch.stack(losses).mean().item()),
            "train_energy_loss":float(torch.stack(e_losses).mean().item()),
            "train_force_loss":float(torch.stack(f_losses).mean().item()),
            "train_stress_loss":float(torch.stack(s_losses).mean().item()) if s_losses else None,
            **{f"valid_{k}":v for k,v in metrics.items()},
            "validation_score":float(score),"learning_rate":lr_now,
            "train_seconds":train_seconds,"valid_seconds":valid_seconds,
            "epoch_seconds":epoch_seconds,"avg_epoch_seconds":avg_epoch,
            "eta_seconds":eta,"steps":len(indices),
            "optimizer_updates":optimizer_updates,"effective_batch_size":args.batch_size,
            "steps_per_second":len(indices)/max(train_seconds,1e-9),
            "stress_samples":stress_sample_count,
            "unique_train_frames_this_epoch":len(set(indices)),
            "cumulative_sampler_cycles":sampler.cycles,
            "mean_gradient_norm":float(torch.stack(grad_norms).mean().item()) if grad_norms else None,
            **(clip_statistics(torch.stack(grad_norms).double().cpu().numpy() if grad_norms else [],
                               args.grad_clip) if args.clip_stats=="on" else {}),
            "gpu_peak_memory_mb":peak_mb,
            "gpu_peak_reserved_mb":reserved_mb,
            "best_checkpoint_saved":False,
        }
        # Count stress samples robustly from the actual training loop.
        if score<best:
            best=score; best_epoch=epoch; stale=0
            rec["best_checkpoint_saved"]=True
            torch.save({"state_dict":model.state_dict(),"config":{
                "max_z":model.max_z,"hidden":args.hidden,"rank":args.rank,
                "radial_channels":args.radial_channels,"cutoff":args.cutoff,
                "decay":float(args.envelope_decay),
                "radial_scalars":bool(args.radial_scalars),
                "radial_species":bool(args.radial_species),
                "angular_quadrupole":bool(args.angular_quadrupole),
                "angular_species_rank":int(args.angular_species_rank),
                "volume_basis":model.volume_basis,"volume_basis_v0":model.volume_basis_v0},
                "history":epoch_rows+[rec],"best_epoch":best_epoch,
                "code_version":code_version(),"provenance":provenance},out)
        else:
            stale+=1
        rec["early_stopped"]=stale>=args.patience
        epoch_rows.append(rec)

        with log_jsonl.open("a",encoding="utf-8") as f: f.write(json.dumps(rec)+"\n")
        with log_csv.open("w" if epoch==1 else "a",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rec))
            if epoch==1: writer.writeheader()
            writer.writerow(rec)
        print("[EPOCH] "+json.dumps(rec,ensure_ascii=False),flush=True)
        if rec["early_stopped"]: break

    training_wall=time.perf_counter()-train_start
    # Always report test metrics from the best validation checkpoint.
    if out.exists():
        best_ckpt=load_checkpoint(out,device)
        model.load_state_dict(best_ckpt["state_dict"])
    test_metrics=evaluate(model,test_cache,device,volume_guard=args.volume_guard,
                          stress_components=args.stress_components) if test_cache else None
    total_seconds=time.perf_counter()-total_start
    summary={
        "started":started,"finished":stamp(),"device":str(device),
        "torch_version":torch.__version__,"cuda_build":torch.version.cuda,
        "gpu_name":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "train_frames":len(train),"valid_frames":len(valid),"test_frames":len(test),
        "best_epoch":best_epoch,"best_validation_score":best,
        "training_wall_seconds":training_wall,"total_wall_seconds":total_seconds,
        "mean_epoch_seconds":float(np.mean(epoch_times)) if epoch_times else None,
        "tensor_cache_seconds":cache_seconds,"tensor_cache":cache_report,
        "batch_frames":bool(args.batch_frames),"split_seconds":split_seconds,
        "data_load_seconds":load_seconds,"test_metrics":test_metrics,
        "checkpoint":str(out),"seed":args.seed,"shuffle":not args.no_shuffle,
        "effective_batch_size":args.batch_size,"stress_per_batch":args.stress_per_batch,
        "neighbor_backend":args.neighbor_backend,"neighbor_skin_A":args.neighbor_skin,
        "neighbor_skin":args.neighbor_skin,"neighbor_builder":args.neighbor_builder,
        "neighbor_stats_per_split":split_stats if args.neighbor_backend=="sparse" else None,
        "lambda_energy":args.lambda_energy,"lambda_force":args.lambda_force,
        "lambda_stress":args.lambda_stress,"stress_loss_unit":args.stress_loss_unit,
        "tf32":args.tf32,"grad_clip":args.grad_clip,"clip_stats":args.clip_stats,
        "volume_guard":args.volume_guard,"envelope_decay_A":args.envelope_decay,
        "rank":args.rank,"hidden":args.hidden,
        "volume_basis":{"basis":model.volume_basis,"v0_A3_per_atom":model.volume_basis_v0,
                        "terms":list(model.volume_terms),
                        "active_parameters_added":volume_basis.active_parameters(
                            model.volume_basis,[int(z) for a in train for z in a.numbers])},
        # Units (s24 F4): one "step" of --max-steps-per-epoch is one structure, not one update.
        "structures_visited":int(sum(r["steps"] for r in epoch_rows)),
        "train_structures_per_second":(sum(r["steps"] for r in epoch_rows)/
                                       max(sum(r["train_seconds"] for r in epoch_rows),1e-9)),
        "structures_per_second_including_validation":(sum(r["steps"] for r in epoch_rows)/
                                                      max(training_wall,1e-9)),
        "stress_loss_equivalent_eV_A3_weight":(
            args.lambda_stress * GPA_PER_EV_A3**2 if args.stress_loss_unit=="GPa"
            else args.lambda_stress
        ),
        "mean_directed_degree":(float(np.mean([item["edge_index"].shape[1]/item["natoms"] for item in train_cache]))
                                if args.neighbor_backend=="sparse" and train_cache else None),
        "radial_species":args.radial_species,"angular_quadrupole":args.angular_quadrupole,
        "angular_species_rank":args.angular_species_rank,
        "elemental_reference_energies_eV":elemental_reference,
        "max_steps_per_epoch":args.max_steps_per_epoch,
        "radial_scalars":bool(args.radial_scalars),
        "parameters":int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "code_version":code_version(),
        "optimizer_updates_per_epoch":int(np.ceil(steps_per_epoch/args.batch_size)),
        "provenance":run_provenance(device=device),
    }
    summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("[SUMMARY] "+json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
