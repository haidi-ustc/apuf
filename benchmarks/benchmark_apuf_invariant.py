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
"""
import argparse, math, time, sys
from itertools import product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress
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


def run_phases(model, z, pos, cell, steps, warmup, device, batch_size, stress_per_batch, backend='dense', edge_index=None, edge_shifts=None):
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


def main():
    ap=argparse.ArgumentParser()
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
    a=ap.parse_args()
    device="cuda" if a.device=="auto" and torch.cuda.is_available() else ("cpu" if a.device=="auto" else a.device)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    dtype=torch.float32
    model=APUFInvariant(hidden=32,rank=4,radial_channels=3,cutoff=4.5,image_range=1,
                        radial_scalars=not a.no_radial_scalars,
                        radial_species=not a.no_radial_species,
                        angular_quadrupole=not a.no_angular_quadrupole,
                        angular_species_rank=a.angular_species_rank).to(device=device,dtype=dtype)
    z=torch.randint(1,119,(a.atoms,),device=device)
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
    if not a.no_phases:
        graph_shifts=_image_shifts(cell,model.cutoff+a.skin,model.image_range,pos.dtype,device)
        sparse_edges,sparse_shifts=dense_reference_graph(
            pos,cell,model.cutoff,graph_shifts,skin=a.skin
        )
        backends=["dense","sparse"] if a.backend=="both" else [a.backend]
        phase_results={}
        for backend in backends:
            ei,es=(sparse_edges,sparse_shifts) if backend=="sparse" else (None,None)
            phase_results[backend]=run_phases(
                model,z,pos,cell,a.steps,a.warmup,device,a.batch_size,
                a.stress_per_batch,backend=backend,edge_index=ei,edge_shifts=es
            )
        if len(backends)==2:
            for phase in ("energy_only","ef_infer","efs_infer","ef_train","efs_train"):
                dense_ms=phase_results["dense"][phase]
                sparse_ms=phase_results["sparse"][phase]
                print(f"speedup_{phase}_dense_over_sparse={dense_ms/sparse_ms:.3f}x")

if __name__=="__main__": main()
