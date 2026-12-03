"""APUF-Invariant single-structure benchmark.

The first block (device= ... peak_memory_bytes=) is the legacy measurement and
is unchanged so earlier numbers stay comparable (since v0.6.7 the model default
has radial_scalars on; pass --no-radial-scalars to reproduce pre-v0.6.7 numbers): E+F+S inference via the
uncached path (pbc tensor, image shifts rebuilt per call).

The phase block measures the path train_apuf.py actually executes (pbc tuple,
image shifts precomputed once per structure as in make_cache):
  energy_only     model forward under no_grad
  ef_infer        E+F, create_graph=False (validation without stress)
  efs_infer       E+F+S, create_graph=False (validation with stress)
  ef_train        E+F, create_graph=True, loss.backward() to parameters
  efs_train       E+F+S, create_graph=True, loss.backward() to parameters
  optimizer       clip_grad_norm_ + AdamW.step, once per optimizer update
and prints a cost model for one optimizer update of --batch-size structures
of which --stress-per-batch carry the stress loss (train_apuf.py defaults).

Model size (stage v0.7.3 I5): --hidden/--rank/--radial-channels/--cutoff/--max-z select
the configuration to time; the defaults (32/4/3/4.5/118) are the historical benchmark
model, so earlier numbers stay comparable. --config-from-ckpt takes the architecture
stored in a checkpoint instead (weights are not needed for timing and are not loaded).
--element Z puts one species on every atom (default: random Z, as before).
--json-out writes parameters, configuration, legacy timings, per-phase latency, peak
memory and the cost-model structures/s.
"""
import argparse, json, math, time, sys
from itertools import product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress, model_from_config
from src.neighbors import dense_reference_graph


def _sync(device):
    if device=="cuda": torch.cuda.synchronize()


def _image_shifts(cell, cutoff, image_range, dtype, device):
    """Same shell rule as train_apuf.make_cache (fully periodic cell)."""
    min_sv=max(float(torch.linalg.svdvals(cell.detach().double().cpu())[-1]),1e-6)
    shell=max(int(image_range),int(math.ceil(float(cutoff)/min_sv)))
    r=range(-shell,shell+1)
    return torch.tensor(list(product(r,r,r)),dtype=dtype,device=device)


def _time_phase(fn, steps, warmup, device):
    for _ in range(warmup): fn()
    _sync(device)
    if device=="cuda": torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for _ in range(steps): fn()
    _sync(device)
    elapsed=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated() if device=="cuda" else None
    return 1000.0*elapsed/steps, peak


def run_phases(model, z, pos, cell, steps, warmup, device, batch_size, stress_per_batch, backend='dense', edge_index=None, edge_shifts=None, peaks=None):
    pbc=(True,True,True)
    shifts=_image_shifts(cell,model.cutoff,model.image_range,pos.dtype,device)
    natoms=z.numel()
    # Fixed synthetic labels; their values do not affect cost.
    e_ref=torch.zeros((),dtype=pos.dtype,device=device)
    f_ref=torch.zeros_like(pos)
    s_ref=torch.zeros((3,3),dtype=pos.dtype,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-6)

    graph_kwargs=({"edge_index":edge_index,"edge_shifts":edge_shifts}
                  if backend=="sparse" else {"image_shifts":shifts})
    def energy_only():
        with torch.no_grad():
            model(z,pos,cell,pbc=pbc,**graph_kwargs)

    def infer(stress):
        def fn():
            energy_force_stress(model,z,pos,cell,create_graph=False,pbc=pbc,
                                compute_stress=stress,**graph_kwargs)
        return fn

    def train(stress):
        def fn():
            e,f,s=energy_force_stress(model,z,pos,cell,create_graph=True,pbc=pbc,
                                      compute_stress=stress,**graph_kwargs)
            loss=(e/natoms-e_ref).square()+10.0*(f-f_ref).square().mean()
            if stress: loss=loss+(s-s_ref).square().mean()
            loss.backward()
        return fn

    def optimizer():
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.0)
        opt.step()

    phases=[("energy_only",energy_only),("ef_infer",infer(False)),("efs_infer",infer(True)),
            ("ef_train",train(False)),("efs_train",train(True))]
    model.train()
    opt.zero_grad(set_to_none=False)
    train(False)()  # materialize .grad so optimizer phase has real work
    phases.append(("optimizer",optimizer))
    results={}
    print(f"phase_backend={backend} num_image_shifts={shifts.shape[0]} "
          f"num_edges={0 if edge_index is None else edge_index.shape[1]} warmup={warmup}")
    for name,fn in phases:
        ms,peak=_time_phase(fn,steps,warmup,device)
        results[name]=ms
        if peaks is not None: peaks[name]=peak
        line=f"phase={name} ms_per_call={ms:.3f}"
        if name!="optimizer": line+=f" atoms_per_second={1000.0*natoms/ms:.1f}"
        if peak is not None: line+=f" peak_memory_bytes={peak}"
        print(line)
    opt.zero_grad(set_to_none=True)

    spb=min(stress_per_batch,batch_size)
    update_ms=(batch_size-spb)*results["ef_train"]+spb*results["efs_train"]+results["optimizer"]
    print(f"cost_model batch_size={batch_size} stress_per_batch={spb} "
          f"ms_per_optimizer_update={update_ms:.3f} "
          f"ms_per_structure={update_ms/batch_size:.3f} "
          f"structures_per_second={1000.0*batch_size/update_ms:.1f}")
    print(f"ratio efs_train/ef_train={results['efs_train']/results['ef_train']:.3f} "
          f"ef_train/ef_infer={results['ef_train']/results['ef_infer']:.3f} "
          f"ef_infer/energy_only={results['ef_infer']/results['energy_only']:.3f}")
    return results


def cost_model(results, batch_size, stress_per_batch):
    """Same arithmetic as the printed cost_model line of run_phases."""
    spb=min(stress_per_batch,batch_size)
    update_ms=(batch_size-spb)*results["ef_train"]+spb*results["efs_train"]+results["optimizer"]
    return {"batch_size":batch_size,"stress_per_batch":spb,"ms_per_optimizer_update":update_ms,
            "ms_per_structure":update_ms/batch_size,"structures_per_second":1000.0*batch_size/update_ms}


def build_parser():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atoms",type=int,default=32)
    ap.add_argument("--steps",type=int,default=10)
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    ap.add_argument("--warmup",type=int,default=3,help="untimed calls per phase")
    ap.add_argument("--batch-size",type=int,default=32,help="cost model: structures per optimizer update")
    ap.add_argument("--stress-per-batch",type=int,default=1,help="cost model: stress samples per update")
    ap.add_argument("--no-phases",action="store_true",help="print only the legacy summary")
    ap.add_argument("--no-radial-scalars",action="store_true",
                    help="disable element-blind radial density channels")
    ap.add_argument("--no-radial-species",action="store_true")
    ap.add_argument("--no-angular-quadrupole",action="store_true")
    ap.add_argument("--angular-species-rank",type=int,default=4)
    ap.add_argument("--backend",choices=["dense","sparse","both"],default="both")
    ap.add_argument("--skin",type=float,default=0.5)
    ap.add_argument("--hidden",type=int,default=32)
    ap.add_argument("--rank",type=int,default=4)
    ap.add_argument("--radial-channels",type=int,default=3)
    ap.add_argument("--cutoff",type=float,default=4.5)
    ap.add_argument("--max-z",type=int,default=118)
    ap.add_argument("--config-from-ckpt",default=None,
                    help="use the architecture stored in this checkpoint (overrides the size/feature flags)")
    ap.add_argument("--element",type=int,default=None,help="atomic number for every atom (default: random Z)")
    ap.add_argument("--json-out",default=None,help="write a JSON artefact with units and counts")
    return ap


def main(argv=None):
    a=build_parser().parse_args(argv)
    device="cuda" if a.device=="auto" and torch.cuda.is_available() else ("cpu" if a.device=="auto" else a.device)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    dtype=torch.float32
    if a.config_from_ckpt:
        config=dict(torch.load(a.config_from_ckpt,map_location="cpu",weights_only=False)["config"])
        model=model_from_config(config).to(device=device,dtype=dtype)
        config_source=str(a.config_from_ckpt)
    else:
        model=APUFInvariant(max_z=a.max_z,hidden=a.hidden,rank=a.rank,radial_channels=a.radial_channels,
                            cutoff=a.cutoff,image_range=1,
                            radial_scalars=not a.no_radial_scalars,
                            radial_species=not a.no_radial_species,
                            angular_quadrupole=not a.no_angular_quadrupole,
                            angular_species_rank=a.angular_species_rank).to(device=device,dtype=dtype)
        config_source="flags"
    if a.element is not None:
        if not 1<=a.element<=model.max_z: raise ValueError("--element outside the model's species table")
        z=torch.full((a.atoms,),a.element,dtype=torch.long,device=device)
    else:
        z=torch.randint(1,model.max_z+1,(a.atoms,),device=device)
    pos=torch.rand((a.atoms,3),device=device,dtype=dtype)*5.0
    cell=torch.eye(3,device=device,dtype=dtype)*10.0
    # Legacy measurement: unchanged semantics and output lines.
    for _ in range(2): energy_force_stress(model,z,pos,cell,create_graph=False,pbc=torch.tensor([True,True,True],device=device))
    if device=="cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for _ in range(a.steps): energy_force_stress(model,z,pos,cell,create_graph=False,pbc=torch.tensor([True,True,True],device=device))
    if device=="cuda": torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    print(f"device={device}")
    print(f"atoms={a.atoms} steps={a.steps}")
    print(f"parameters={sum(p.numel() for p in model.parameters())}")
    print(f"seconds={elapsed:.6f}")
    print(f"milliseconds_per_step={1000*elapsed/a.steps:.3f}")
    print(f"atoms_per_second={a.atoms*a.steps/elapsed:.1f}")
    if device=="cuda": print(f"peak_memory_bytes={torch.cuda.max_memory_allocated()}")
    print(f"radial_scalars={model.radial_scalars}")
    report={"device":device,"dtype":"float32","atoms":a.atoms,"steps":a.steps,"warmup":a.warmup,
            "config_source":config_source,
            "config":{"max_z":model.max_z,"hidden":model.hidden,"rank":model.rank,
                      "radial_channels":model.radial_channels,"cutoff":model.cutoff,
                      "radial_scalars":model.radial_scalars,"radial_species":model.radial_species,
                      "angular_quadrupole":model.angular_quadrupole,
                      "angular_species_rank":model.angular_species_rank},
            "element":a.element,"parameters":sum(p.numel() for p in model.parameters()),
            "legacy":{"unit_note":"E+F+S inference, uncached dense path, per call",
                      "milliseconds_per_step":1000*elapsed/a.steps,
                      "atoms_per_second":a.atoms*a.steps/elapsed,
                      "peak_memory_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None},
            "phases":{}}
    if not a.no_phases:
        graph_shifts=_image_shifts(cell,model.cutoff+a.skin,model.image_range,pos.dtype,device)
        sparse_edges,sparse_shifts=dense_reference_graph(
            pos,cell,model.cutoff,graph_shifts,skin=a.skin
        )
        backends=["dense","sparse"] if a.backend=="both" else [a.backend]
        phase_results={}
        for backend in backends:
            ei,es=(sparse_edges,sparse_shifts) if backend=="sparse" else (None,None)
            peaks={}
            phase_results[backend]=run_phases(
                model,z,pos,cell,a.steps,a.warmup,device,a.batch_size,
                a.stress_per_batch,backend=backend,edge_index=ei,edge_shifts=es,peaks=peaks
            )
            report["phases"][backend]={"ms_per_call":phase_results[backend],
                                       "peak_memory_bytes":peaks,
                                       "cost_model":cost_model(phase_results[backend],a.batch_size,
                                                               a.stress_per_batch)}
        if len(backends)==2:
            for phase in ("energy_only","ef_infer","efs_infer","ef_train","efs_train"):
                dense_ms=phase_results["dense"][phase]
                sparse_ms=phase_results["sparse"][phase]
                print(f"speedup_{phase}_dense_over_sparse={dense_ms/sparse_ms:.3f}x")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.json_out).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print(f"json_out={a.json_out}")
    return report

if __name__=="__main__": main()
