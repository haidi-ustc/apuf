"""APUF-Invariant: compact O(3)-invariant scalar-energy potential.

The model predicts one total scalar energy. Forces and stress are obtained
from derivatives of that same energy. It uses radial LECER features plus
Gram invariants of a small set of radial-weighted direction moments.
"""
from __future__ import annotations
from itertools import product
import torch
from torch import nn


class APUFInvariant(nn.Module):
    def __init__(
        self, max_z=118, hidden=64, rank=8, radial_channels=4,
        cutoff=5.0, decay=2.0, image_range=1, alpha=0.25, radial_scalars=True,
    ):
        super().__init__()
        if rank < 1 or hidden < rank or radial_channels < 1:
            raise ValueError("require hidden >= rank >= 1 and radial_channels >= 1")
        self.max_z=int(max_z); self.hidden=int(hidden); self.rank=int(rank)
        self.radial_channels=int(radial_channels)
        self.cutoff=float(cutoff); self.decay=float(decay)
        self.image_range=int(image_range); self.alpha=float(alpha)
        # Default on since v0.6.7 (opt-in in v0.6.6): append K per-atom radial
        # densities d[n,k] = sum_{j,s} g_k(r) * fc(r) to the radial readout input.
        # radial_scalars=False reproduces v0.6.5 exactly (same parameters, init
        # and numerics). Rebuild checkpointed models with model_from_config().
        self.radial_scalars=bool(radial_scalars)

        self.element=nn.Embedding(max_z+1,hidden)
        # Learnable per-element reference energy; initialized from training
        # composition regression in train_apuf.py.
        self.atomic_energy=nn.Parameter(torch.zeros(max_z+1))
        self.neighbor_basis=nn.Embedding(max_z+1,rank)
        self.low_rank=nn.Parameter(torch.empty(max_z+1,hidden,rank))
        nn.init.normal_(self.element.weight,std=0.08)
        nn.init.normal_(self.neighbor_basis.weight,std=0.08)
        nn.init.normal_(self.low_rank,std=0.02)

        # Radial invariant branch.
        self.radial_readout=nn.Sequential(
            nn.Linear(hidden+rank+(radial_channels if self.radial_scalars else 0),hidden),
            nn.SiLU(),nn.Linear(hidden,1)
        )
        # Angular branch: K weighted vector moments -> KxK Gram invariants.
        self.angular_coeff=nn.Embedding(max_z+1,radial_channels)
        nn.init.normal_(self.angular_coeff.weight,std=0.05)
        self.angular_readout=nn.Sequential(
            nn.Linear(radial_channels*radial_channels,hidden//2),
            nn.SiLU(),nn.Linear(hidden//2,1)
        )
        shifts=list(product(range(-image_range,image_range+1),repeat=3))
        self.register_buffer("image_shifts",torch.tensor(shifts,dtype=torch.get_default_dtype()),persistent=False)

    def forward(self, atomic_numbers, positions, cell, strain=None, pbc=None, image_shifts=None):
        z=atomic_numbers.to(device=positions.device,dtype=torch.long)
        if z.ndim!=1 or positions.shape!=(z.numel(),3):
            raise ValueError("atomic_numbers [N], positions [N,3] required")
        if z.numel()==0: raise ValueError("empty structures are not supported")
        if z.device.type=="cpu" and (int(z.min())<1 or int(z.max())>self.max_z):
            raise ValueError("atomic number out of range")
        if cell.shape!=(3,3): raise ValueError("cell must be [3,3]")
        if strain is not None:
            eye=torch.eye(3,dtype=positions.dtype,device=positions.device)
            deformation=eye+strain
            pos=positions@deformation.T
            lat=cell@deformation.T
        else:
            pos,lat=positions,cell
        n=z.numel()
        if image_shifts is not None:
            # Training/evaluation cache supplies integer lattice shifts once per
            # structure, avoiding per-forward SVD, .item() and CUDA sync.
            shifts=image_shifts.to(dtype=positions.dtype,device=positions.device)
        else:
            if pbc is None:
                pbc_mask=torch.ones(3,dtype=torch.bool,device=positions.device)
            else:
                pbc_mask=torch.as_tensor(pbc,dtype=torch.bool,device=positions.device).reshape(3)
            if bool(pbc_mask.any()):
                periodic_rows=lat[pbc_mask]
                min_singular=float(torch.linalg.svdvals(periodic_rows.detach())[-1].clamp_min(1e-6))
                shell=max(self.image_range,int(torch.ceil(torch.tensor(self.cutoff/min_singular)).item()))
            else:
                shell=0
            shift_ranges=[range(-shell,shell+1) if bool(pbc_mask[k]) else range(0,1) for k in range(3)]
            shifts=torch.tensor(list(product(*shift_ranges)),dtype=positions.dtype,device=positions.device)
        image_vectors=shifts@lat
        # Row-vector convention. dr points from image-neighbor j to center i.
        dr=pos[:,None,None,:]-(pos[None,:,None,:]+image_vectors[None,None,:,:])
        dist=torch.linalg.vector_norm(dr,dim=-1)
        zero_shift=(shifts.abs().sum(-1)==0)
        self_pair=torch.eye(n,dtype=torch.bool,device=pos.device)
        excluded=self_pair[:,:,None]&zero_shift[None,None,:]
        inside=(dist<self.cutoff)&(~excluded)
        x=(dist/self.cutoff).clamp(0.0,1.0)
        cutoff_env=0.5*(torch.cos(torch.pi*x)+1.0)
        envelope=torch.where(inside,cutoff_env*torch.exp(-dist/self.decay),torch.zeros_like(dist))

        # Radial LECER branch.
        pair_weight=envelope.sum(dim=-1)
        env=pair_weight@self.neighbor_basis(z)
        base=self.element(z)
        mod=torch.einsum("ndr,nr->nd",self.low_rank[z],torch.tanh(env))
        h=base+self.alpha*mod
        if self.radial_scalars:
            # Single-element data collapses env to one fixed-shape density per
            # atom (env = pair_weight @ b_Z is rank 1). K Gaussian-shell
            # densities give the readout K independent radial shapes.
            gauss=self._gaussian_basis(dist,pos.dtype)
            density=(gauss*(inside.to(pos.dtype)*cutoff_env).unsqueeze(-1)).sum(dim=(1,2))
            e_rad=self.radial_readout(torch.cat([h,env,density],dim=-1)).squeeze(-1)
        else:
            gauss=None
            e_rad=self.radial_readout(torch.cat([h,env],dim=-1)).squeeze(-1)

        # O(3)-invariant angular branch. For each radial channel, aggregate
        # weighted unit directions; the Gram matrix removes orientation.
        #   moments[n,k] = sum_{j,s} w[n,j,s,k] * dr[n,j,s] / |dr[n,j,s]|
        # The 1/|dr| factor is folded into the per-pair scalar weight [N,N,S]
        # instead of materializing unit vectors [N,N,S,3] (identical value,
        # one fewer pair-sized tensor in forward/backward/double-backward).
        safe_dist=dist.clamp_min(1e-8)
        pair_scale=inside.to(pos.dtype)*cutoff_env/safe_dist
        if gauss is None:
            gauss=self._gaussian_basis(dist,pos.dtype)
        radial_basis=gauss*pair_scale.unsqueeze(-1)
        coeff=torch.sigmoid(self.angular_coeff(z)) # [N,K]
        weighted=radial_basis*coeff[:,None,None,:]
        moments=torch.einsum("njsk,njsd->nkd",weighted,dr)
        gram=torch.einsum("nkd,nld->nkl",moments,moments)
        e_ang=self.angular_readout(gram.reshape(n,-1)).squeeze(-1)
        return (e_rad+e_ang+self.atomic_energy[z]).sum()

    def _gaussian_basis(self, dist, dtype):
        """Gaussian shells g_k(r), k=1..K, centred on k*rc/(K+1). Shape [N,N,S,K]."""
        centers=(torch.arange(self.radial_channels,device=dist.device,dtype=dtype)+1.0)
        centers=centers/(self.radial_channels+1.0)*self.cutoff
        widths=self.cutoff/(self.radial_channels+1.0)
        return torch.exp(-((dist.unsqueeze(-1)-centers)**2)/(2.0*widths**2))


def model_from_config(config):
    """Build APUFInvariant from a checkpoint config.

    Checkpoints written before v0.6.6 have no "radial_scalars" key and were
    produced with the feature off, so a missing key means False, not the
    constructor default.
    """
    config=dict(config)
    config.setdefault("radial_scalars",False)
    return APUFInvariant(**config)


def energy_force_stress(model, atomic_numbers, positions, cell, create_graph=True, pbc=None, compute_stress=True, image_shifts=None):
    pos=positions.detach().clone().requires_grad_(True)
    eps=torch.zeros((3,3),dtype=pos.dtype,device=pos.device,requires_grad=True)
    eps_sym=0.5*(eps+eps.T)
    energy=model(atomic_numbers,pos,cell,strain=eps_sym,pbc=pbc,image_shifts=image_shifts)
    force=-torch.autograd.grad(energy,pos,create_graph=create_graph,retain_graph=True)[0]
    stress=None
    periodic=any(pbc) if isinstance(pbc,(tuple,list)) else bool(torch.as_tensor(pbc if pbc is not None else [True,True,True]).any())
    if compute_stress and periodic:
        dEdeps=torch.autograd.grad(energy,eps,create_graph=create_graph,retain_graph=True)[0]
        volume=torch.linalg.det(cell).abs()
        if not bool((volume>1e-12).detach()): raise ValueError("periodic cell volume must be nonzero")
        stress=0.5*(dEdeps+dEdeps.T)/volume
    return energy,force,stress
