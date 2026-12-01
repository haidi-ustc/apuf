"""APUF-Invariant training: shuffled coverage, epoch-only logs, cached tensors and balanced task sampling."""
from __future__ import annotations
import argparse, json, random, time, csv
from pathlib import Path
import numpy as np
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress
from src.data_pipeline import load_ase_atoms, prepare_dataset


def code_version():
    try:
        return (Path(__file__).resolve().parent/"VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return None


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


def make_cache(structures, device, cutoff, image_range=1, neighbor_backend="sparse", neighbor_skin=0.5):
    """Cache labels, geometry and either a sparse ASE edge list or dense image shifts."""
    from src.neighbors import build_neighbor_graph
    cache=[]
    for atoms in structures:
        energy,forces,stress=get_labels(atoms)
        pbc_tuple=tuple(bool(x) for x in atoms.pbc)
        if neighbor_backend == "sparse":
            # ASE builds only the actual nearby directed edges; no per-structure
            # SVD or dense periodic image grid is needed on this path.
            edge_index, edge_shifts = build_neighbor_graph(atoms, cutoff, neighbor_skin)
            edge_shifts=edge_shifts.to(dtype=torch.float32)
            integer_shifts=np.zeros((0,3),dtype=np.float32)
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
        if device.type=="cuda":
            for key,value in item.items():
                if isinstance(value,torch.Tensor):
                    value=value.pin_memory()
                    item[key]=value.to(device,non_blocking=True)
        else:
            for key,value in item.items():
                if isinstance(value,torch.Tensor):
                    item[key]=value.to(device)
        cache.append(item)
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


def evaluate(model, cache, device):
    """Aggregate errors on device and synchronize only once per split."""
    e_sum=torch.zeros((),device=device)
    f_sum=torch.zeros((),device=device)
    s_sum=torch.zeros((),device=device)
    e_count=f_count=s_count=0
    model.eval()
    for item in cache:
        with torch.enable_grad():
            energy,force,stress=energy_force_stress(
                model,item["z"],item["pos"],item["cell"],
                create_graph=False,pbc=item["pbc"],compute_stress=item["stress"] is not None,
                image_shifts=item["image_shifts"],
                edge_index=item["edge_index"],edge_shifts=item["edge_shifts"]
            )
        e_sum=e_sum+(energy.detach()/item["natoms"]-item["energy"]/item["natoms"]).abs()
        f_sum=f_sum+(force.detach()-item["force"]).abs().sum()
        e_count+=1
        f_count+=item["force"].numel()
        if item["stress"] is not None and stress is not None:
            s_sum=s_sum+(stress.detach()-item["stress"]).abs().sum()
            s_count+=item["stress"].numel()
    sync(device)
    return {
        "energy_mae_eV_atom":float((e_sum/max(e_count,1)).item()),
        "force_mae_eV_A":float((f_sum/max(f_count,1)).item()),
        "stress_mae_eV_A3":float((s_sum/max(s_count,1)).item()) if s_count else None,
    }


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


def main():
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
    ap.add_argument("--neighbor-skin",type=float,default=0.5)
    ap.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    ap.add_argument("--lambda-energy",type=float,default=1.0)
    ap.add_argument("--lambda-force",type=float,default=10.0)
    ap.add_argument("--lambda-stress",type=float,default=1.0)
    ap.add_argument("--stress-per-batch",type=int,default=1,
                    help="number of stress-labelled structures sampled per optimizer batch")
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
    ap.add_argument("--no-shuffle",action="store_true")
    args=ap.parse_args()
    if args.batch_size<1: ap.error("--batch-size must be >=1")
    if args.stress_per_batch<0: ap.error("--stress-per-batch must be >=0")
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
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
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
    train_cache=make_cache(train,device,args.cutoff,neighbor_backend=args.neighbor_backend,
                           neighbor_skin=args.neighbor_skin)
    valid_cache=make_cache(valid,device,args.cutoff,neighbor_backend=args.neighbor_backend,
                           neighbor_skin=args.neighbor_skin)
    test_cache=make_cache(test,device,args.cutoff,neighbor_backend=args.neighbor_backend,
                          neighbor_skin=args.neighbor_skin) if test else []
    cache_seconds=time.perf_counter()-t
    print(f"[DATA] tensor_cache_seconds={cache_seconds:.2f} cache_device={device}",flush=True)
    if args.neighbor_backend=="sparse":
        edge_counts=[int(item["edge_index"].shape[1]) for item in train_cache]
        atom_counts=[int(item["natoms"]) for item in train_cache]
        total_edges=sum(edge_counts)
        total_atoms=sum(atom_counts)
        print(f"[NEIGHBORS] backend=sparse total_edges={total_edges} "
              f"mean_edges_per_structure={float(np.mean(edge_counts)):.1f} "
              f"mean_directed_degree={total_edges/max(total_atoms,1):.2f} "
              f"skin_A={args.neighbor_skin}",flush=True)
    else:
        print("[NEIGHBORS] backend=dense (reference implementation)",flush=True)

    max_z=max(int(a.numbers.max()) for a in train+valid+test)
    model=APUFInvariant(max_z=max(118,max_z),hidden=args.hidden,rank=args.rank,
                        radial_channels=args.radial_channels,cutoff=args.cutoff,
                        radial_scalars=args.radial_scalars,radial_species=args.radial_species,
                        angular_quadrupole=args.angular_quadrupole,
                        angular_species_rank=args.angular_species_rank).to(device=device,dtype=torch.float32)
    print(f"[MODEL] parameters={sum(p.numel() for p in model.parameters())} hidden={args.hidden} "
          f"rank={args.rank} radial_channels={args.radial_channels} cutoff={args.cutoff} "
          f"radial_scalars={args.radial_scalars} radial_species={args.radial_species} "
          f"angular_quadrupole={args.angular_quadrupole} angular_species_rank={args.angular_species_rank} "
          f"neighbor_backend={args.neighbor_backend}",flush=True)
    elemental_reference=fit_elemental_reference(model,train,device)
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

    sampler=CoverageShuffle(len(train),args.seed)
    best=float("inf"); best_epoch=0; stale=0
    epoch_rows=[]; epoch_times=[]; global_step=0
    steps_per_epoch=min(len(train),args.max_steps_per_epoch) if args.max_steps_per_epoch else len(train)
    print(f"[TRAIN] epochs={args.epochs} train={len(train)} sampled_per_epoch={steps_per_epoch} "
          f"effective_batch_size={args.batch_size} optimizer_updates={int(np.ceil(steps_per_epoch/args.batch_size))} "
          f"stress_per_batch={args.stress_per_batch} shuffle={not args.no_shuffle}",flush=True)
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
            batch_n=len(batch_indices)
            # Select stress-labelled structures independently of energy/force order.
            stress_candidates=[ix for ix in batch_indices if train_cache[ix]["stress"] is not None]
            stress_selected=set(stress_candidates[:args.stress_per_batch])
            opt.zero_grad(set_to_none=True)
            batch_loss_value=torch.zeros((),device=device)
            batch_e_value=torch.zeros((),device=device)
            batch_f_value=torch.zeros((),device=device)
            batch_s_values=[]

            for ix in batch_indices:
                item=train_cache[ix]
                do_stress=ix in stress_selected
                energy,force,stress=energy_force_stress(
                    model,item["z"],item["pos"],item["cell"],create_graph=True,
                    pbc=item["pbc"],compute_stress=do_stress,image_shifts=item["image_shifts"],
                    edge_index=item["edge_index"],edge_shifts=item["edge_shifts"]
                )
                le=(energy/item["natoms"]-item["energy"]/item["natoms"]).square()
                lf=(force-item["force"]).square().mean()
                loss=(args.lambda_energy*le+args.lambda_force*lf)/batch_n
                if do_stress and stress is not None and item["stress"] is not None:
                    stress_sample_count+=1
                    ls=(stress-item["stress"]).square().mean()
                    # One or a few stress samples estimate the batch-average stress loss.
                    loss=loss+args.lambda_stress*ls/max(1,len(stress_selected))
                    batch_s_values.append(ls.detach())
                loss.backward()
                batch_loss_value=batch_loss_value+loss.detach()
                batch_e_value=batch_e_value+le.detach()/batch_n
                batch_f_value=batch_f_value+lf.detach()/batch_n
                global_step+=1

            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.0)
            grad_norms.append(grad_norm.detach())
            opt.step()
            optimizer_updates+=1
            losses.append(batch_loss_value.detach())
            e_losses.append(batch_e_value.detach())
            f_losses.append(batch_f_value.detach())
            if batch_s_values:
                batch_s_values=torch.stack(batch_s_values).mean()
                s_losses.append(batch_s_values.detach())

        sync(device)
        train_seconds=time.perf_counter()-epoch_start
        valid_start=time.perf_counter()
        metrics=evaluate(model,valid_cache,device)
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
                "radial_scalars":bool(args.radial_scalars),
                "radial_species":bool(args.radial_species),
                "angular_quadrupole":bool(args.angular_quadrupole),
                "angular_species_rank":int(args.angular_species_rank)},
                "history":epoch_rows+[rec],"best_epoch":best_epoch,
                "code_version":code_version()},out)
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
        best_ckpt=torch.load(out,map_location=device,weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"])
    test_metrics=evaluate(model,test_cache,device) if test_cache else None
    total_seconds=time.perf_counter()-total_start
    summary={
        "started":started,"finished":stamp(),"device":str(device),
        "torch_version":torch.__version__,"cuda_build":torch.version.cuda,
        "gpu_name":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "train_frames":len(train),"valid_frames":len(valid),"test_frames":len(test),
        "best_epoch":best_epoch,"best_validation_score":best,
        "training_wall_seconds":training_wall,"total_wall_seconds":total_seconds,
        "mean_epoch_seconds":float(np.mean(epoch_times)) if epoch_times else None,
        "tensor_cache_seconds":cache_seconds,"split_seconds":split_seconds,
        "data_load_seconds":load_seconds,"test_metrics":test_metrics,
        "checkpoint":str(out),"seed":args.seed,"shuffle":not args.no_shuffle,
        "effective_batch_size":args.batch_size,"stress_per_batch":args.stress_per_batch,
        "neighbor_backend":args.neighbor_backend,"neighbor_skin_A":args.neighbor_skin,
        "mean_directed_degree":(float(np.mean([item["edge_index"].shape[1]/item["natoms"] for item in train_cache]))
                                if args.neighbor_backend=="sparse" and train_cache else None),
        "radial_species":args.radial_species,"angular_quadrupole":args.angular_quadrupole,
        "angular_species_rank":args.angular_species_rank,
        "elemental_reference_energies_eV":elemental_reference,
        "max_steps_per_epoch":args.max_steps_per_epoch,
        "radial_scalars":bool(args.radial_scalars),
        "parameters":int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "code_version":code_version(),
        "optimizer_updates_per_epoch":int(np.ceil(steps_per_epoch/args.batch_size))
    }
    summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("[SUMMARY] "+json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
