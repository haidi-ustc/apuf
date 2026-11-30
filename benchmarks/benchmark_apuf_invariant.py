import argparse, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--atoms",type=int,default=32)
    ap.add_argument("--steps",type=int,default=10)
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=ap.parse_args()
    device="cuda" if a.device=="auto" and torch.cuda.is_available() else ("cpu" if a.device=="auto" else a.device)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    dtype=torch.float32
    model=APUFInvariant(hidden=32,rank=4,radial_channels=3,cutoff=4.5,image_range=1).to(device=device,dtype=dtype)
    z=torch.randint(1,119,(a.atoms,),device=device)
    pos=torch.rand((a.atoms,3),device=device,dtype=dtype)*5.0
    cell=torch.eye(3,device=device,dtype=dtype)*10.0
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

if __name__=="__main__": main()
