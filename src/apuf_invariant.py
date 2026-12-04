"""APUF-Invariant v0.7.0.

Compact scalar-energy potential with:
- radial LECER + Gaussian radial densities;
- species-conditioned radial shell features;
- first- and second-order angular invariants;
- dense reference and sparse edge-list execution paths.

The sparse path is intended for production inference/training.  Its edge list
must contain every periodic pair within cutoff + skin, including periodic
self-images but excluding only (i == j, zero lattice shift).
"""
from __future__ import annotations
from contextlib import nullcontext
from itertools import product
import torch
from torch import nn

from src import volume_basis as _vb


class APUFInvariant(nn.Module):
    def __init__(
        self, max_z=118, hidden=64, rank=8, radial_channels=4,
        cutoff=5.0, decay=2.0, image_range=1, alpha=0.25,
        radial_scalars=True, radial_species=True, angular_quadrupole=True,
        angular_species_rank=4, volume_basis="off", volume_basis_v0=None,
    ):
        super().__init__()
        if rank < 1 or hidden < rank or radial_channels < 1:
            raise ValueError("require hidden >= rank >= 1 and radial_channels >= 1")
        self.max_z=int(max_z); self.hidden=int(hidden); self.rank=int(rank)
        self.radial_channels=int(radial_channels)
        self.cutoff=float(cutoff); self.decay=float(decay)
        self.image_range=int(image_range); self.alpha=float(alpha)
        self.radial_scalars=bool(radial_scalars)
        self.radial_species=bool(radial_species)
        self.angular_quadrupole=bool(angular_quadrupole)
        self.angular_species_rank=int(angular_species_rank)
        if self.angular_species_rank < 0:
            raise ValueError("angular_species_rank must be non-negative")

        self.element=nn.Embedding(max_z+1,hidden)
        self.atomic_energy=nn.Parameter(torch.zeros(max_z+1))
        self.neighbor_basis=nn.Embedding(max_z+1,rank)
        self.low_rank=nn.Parameter(torch.empty(max_z+1,hidden,rank))
        nn.init.normal_(self.element.weight,std=0.08)
        nn.init.normal_(self.neighbor_basis.weight,std=0.08)
        nn.init.normal_(self.low_rank,std=0.02)

        radial_extra=(radial_channels if self.radial_scalars else 0)
        species_extra=(radial_channels*rank if self.radial_species else 0)
        self.radial_readout=nn.Sequential(
            nn.Linear(hidden+rank+radial_extra+species_extra,hidden),
            nn.SiLU(),nn.Linear(hidden,1)
        )

        self.angular_coeff=nn.Embedding(max_z+1,radial_channels)
        nn.init.normal_(self.angular_coeff.weight,std=0.05)
        # Low-rank center/neighbor element interaction for angular edge weights:
        # beta_ijk = sigmoid(a[Z_i,k] + <c[Z_i,k,:], d[Z_j,:]>).
        # Rank zero preserves the pre-v0.7 angular coefficient exactly.
        if self.angular_species_rank:
            self.angular_center_species=nn.Embedding(
                max_z+1,radial_channels*self.angular_species_rank
            )
            self.angular_neighbor_species=nn.Embedding(max_z+1,self.angular_species_rank)
            nn.init.normal_(self.angular_center_species.weight,std=0.02)
            nn.init.normal_(self.angular_neighbor_species.weight,std=0.02)
        else:
            self.angular_center_species=None
            self.angular_neighbor_species=None
        angular_factor=2 if self.angular_quadrupole else 1
        self.angular_readout=nn.Sequential(
            nn.Linear(angular_factor*radial_channels*radial_channels,hidden//2),
            nn.SiLU(),nn.Linear(hidden//2,1)
        )
        shifts=list(product(range(-image_range,image_range+1),repeat=3))
        self.register_buffer("image_shifts",torch.tensor(shifts,dtype=torch.get_default_dtype()),persistent=False)
        # s24 V1 volume basis (src/volume_basis.py has the exact form). Registered last and
        # zero-initialised, so no RNG draw and no earlier parameter changes; 'off' registers
        # nothing, so state_dict, parameter order and every output are those of v0.7.2.
        self.volume_basis,self.volume_basis_v0=_vb.check(volume_basis,volume_basis_v0)
        self.volume_terms=_vb.resolve(self.volume_basis)
        if self.volume_terms:
            self.volume_coeff=nn.Parameter(torch.zeros(max_z+1,len(self.volume_terms)))
        else:
            self.volume_coeff=None

    def _gaussian_basis(self, dist, dtype):
        centers=(torch.arange(self.radial_channels,device=dist.device,dtype=dtype)+1.0)
        centers=centers/(self.radial_channels+1.0)*self.cutoff
        widths=self.cutoff/(self.radial_channels+1.0)
        return torch.exp(-((dist.unsqueeze(-1)-centers)**2)/(2.0*widths**2))

    @staticmethod
    def _gram(moments):
        return torch.einsum("nkd,nld->nkl",moments,moments)

    @staticmethod
    def _quadrupole_gram(q):
        # q[n,k,a,b] is a symmetric traceless rank-2 moment.
        return torch.einsum("nkab,nlab->nkl",q,q)

    @staticmethod
    def _require_positive_volume(ok):
        """Fail loudly on V/N <= 0 instead of producing inf/NaN from 1/v or ln v. On CPU the check
        raises ValueError; on an accelerator it is a device-side assert (torch._assert_async), so the
        training step gains no host synchronisation and still aborts."""
        if ok.device.type=="cpu" or not hasattr(torch,"_assert_async"):
            if not bool(ok.all()):
                raise ValueError("volume basis: periodic frame with non-positive volume per atom")
        else:
            torch._assert_async(ok.all())

    def _volume_atom_energies(self,z,v):
        """Per-atom volume-basis energy phi_{z_i}(v_i) in eV; v [N] > 0 is the volume per atom of
        each atom's frame. Monomials as src/volume_basis.py: v/v0, (v/v0)^2, v0/v, ln(v/v0)."""
        x=v/self.volume_basis_v0
        build={"v":lambda: x,"v2":lambda: x*x,"inv":lambda: 1.0/x,"ln":lambda: torch.log(x)}
        features=torch.stack([build[t]() for t in self.volume_terms],dim=-1)
        return (self.volume_coeff[z].to(v.dtype)*features).sum(-1)

    def _volume_energy(self,z,lat,pbc):
        """E_vol of one frame; zero contribution (not added) unless periodic in all directions."""
        if pbc is not None and not all(bool(x) for x in pbc):
            return None
        v=torch.linalg.det(lat).abs()/z.numel()
        self._require_positive_volume(v>0)
        return self._volume_atom_energies(z,v.expand(z.numel())).sum()

    def _forward_dense(self,z,pos,lat,pbc=None,image_shifts=None):
        n=z.numel()
        if image_shifts is not None:
            shifts=image_shifts.to(dtype=pos.dtype,device=pos.device)
        else:
            if pbc is None:
                pbc_mask=torch.ones(3,dtype=torch.bool,device=pos.device)
            else:
                pbc_mask=torch.as_tensor(pbc,dtype=torch.bool,device=pos.device).reshape(3)
            if bool(pbc_mask.any()):
                periodic_rows=lat[pbc_mask]
                min_singular=float(torch.linalg.svdvals(periodic_rows.detach())[-1].clamp_min(1e-6))
                shell=max(self.image_range,int(torch.ceil(torch.tensor(self.cutoff/min_singular)).item()))
            else:
                shell=0
            ranges=[range(-shell,shell+1) if bool(pbc_mask[k]) else range(0,1) for k in range(3)]
            shifts=torch.tensor(list(product(*ranges)),dtype=pos.dtype,device=pos.device)

        image_vectors=shifts@lat
        dr=pos[:,None,None,:]-(pos[None,:,None,:]+image_vectors[None,None,:,:])
        dist=torch.linalg.vector_norm(dr,dim=-1)
        zero_shift=(shifts.abs().sum(-1)==0)
        self_pair=torch.eye(n,dtype=torch.bool,device=pos.device)
        excluded=self_pair[:,:,None]&zero_shift[None,None,:]
        inside=(dist<self.cutoff)&(~excluded)
        x=(dist/self.cutoff).clamp(0.0,1.0)
        cutoff_env=0.5*(torch.cos(torch.pi*x)+1.0)
        base_weight=inside.to(pos.dtype)*cutoff_env
        envelope=torch.where(inside,cutoff_env*torch.exp(-dist/self.decay),torch.zeros_like(dist))

        pair_weight=envelope.sum(dim=-1)
        env=pair_weight@self.neighbor_basis(z)
        base=self.element(z)
        h=base+self.alpha*torch.einsum("ndr,nr->nd",self.low_rank[z],torch.tanh(env))

        gauss=self._gaussian_basis(dist,pos.dtype)
        radial_parts=[h,env]
        if self.radial_scalars:
            density=(gauss*base_weight.unsqueeze(-1)).sum(dim=(1,2))
            radial_parts.append(density)
        if self.radial_species:
            # K radial shells x R learned neighbor-species channels.
            species_weight=gauss*base_weight.unsqueeze(-1)
            species_radial=torch.einsum("njsk,jr->nkr",species_weight,self.neighbor_basis(z))
            radial_parts.append(species_radial.reshape(n,-1))
        e_rad=self.radial_readout(torch.cat(radial_parts,dim=-1)).squeeze(-1)

        safe_dist=dist.clamp_min(1e-8)
        pair_scale=base_weight/safe_dist
        coeff_base=self.angular_coeff(z)[:,None,None,:]
        if self.angular_species_rank:
            center_factor=self.angular_center_species(z).reshape(
                n,self.radial_channels,self.angular_species_rank
            )
            neighbor_factor=self.angular_neighbor_species(z)
            pair_interaction=torch.einsum("nkr,jr->njk",center_factor,neighbor_factor)
            coeff=torch.sigmoid(coeff_base+pair_interaction[:,:,None,:])
        else:
            coeff=torch.sigmoid(coeff_base)
        weighted=gauss*pair_scale.unsqueeze(-1)*coeff
        moments=torch.einsum("njsk,njsd->nkd",weighted,dr)
        angular_features=[self._gram(moments)]

        if self.angular_quadrupole:
            # Q_k = sum w_k (u u^T - I/3), computed without a [N,N,S,3] unit-vector tensor.
            q_weight=gauss*(base_weight/safe_dist.square()).unsqueeze(-1)*coeff
            trace=(gauss*base_weight.unsqueeze(-1)*coeff).sum(dim=(1,2))
            qxx=(q_weight*dr[...,0,None]*dr[...,0,None]).sum(dim=(1,2))-trace/3.0
            qyy=(q_weight*dr[...,1,None]*dr[...,1,None]).sum(dim=(1,2))-trace/3.0
            qzz=(q_weight*dr[...,2,None]*dr[...,2,None]).sum(dim=(1,2))-trace/3.0
            qxy=(q_weight*dr[...,0,None]*dr[...,1,None]).sum(dim=(1,2))
            qxz=(q_weight*dr[...,0,None]*dr[...,2,None]).sum(dim=(1,2))
            qyz=(q_weight*dr[...,1,None]*dr[...,2,None]).sum(dim=(1,2))
            q=torch.stack((
                torch.stack((qxx,qxy,qxz),dim=-1),
                torch.stack((qxy,qyy,qyz),dim=-1),
                torch.stack((qxz,qyz,qzz),dim=-1),
            ),dim=-2)
            angular_features.append(self._quadrupole_gram(q))

        e_ang=self.angular_readout(torch.cat([x.reshape(n,-1) for x in angular_features],dim=-1)).squeeze(-1)
        return (e_rad+e_ang+self.atomic_energy[z]).sum()

    def _forward_sparse(self,z,pos,lat,edge_index,edge_shifts):
        """O(E K) edge-list path; edge topology is fixed for this evaluation."""
        edge_i=edge_index[0].to(device=pos.device,dtype=torch.long)
        edge_j=edge_index[1].to(device=pos.device,dtype=torch.long)
        shifts=edge_shifts.to(device=pos.device,dtype=pos.dtype)
        return self._sparse_atom_energies(z,pos,edge_i,edge_j,shifts,shifts@lat).sum()

    def forward_frames(self, atomic_numbers, positions, cells, strain, atom_frame, edge_index,
                       edge_shifts, n_frames, periodic=None):
        """Per-frame energies [B] of B frames concatenated along the atom axis (s24 S3).

        positions [N,3] and atomic_numbers [N] are the frames' atoms in order; atom_frame [N]
        names each atom's frame; cells and strain are [B,3,3]; edge_index [2,E] is already
        offset into the concatenated atom numbering and edge_shifts [E,3] are the integer
        image shifts. Each frame is deformed by its own (I + strain_b) exactly as forward()
        deforms a single frame, so d(sum_b E_b)/d(strain_b) = dE_b/d(strain_b). Frames share
        no edges, hence every per-atom quantity equals the single-frame one.
        periodic [B] bools (fully periodic frames) is needed only with a volume basis.
        """
        z=atomic_numbers.to(device=positions.device,dtype=torch.long)
        eye=torch.eye(3,dtype=positions.dtype,device=positions.device)
        deformation=eye+strain
        pos=torch.einsum("ni,nji->nj",positions,deformation[atom_frame])
        lat=cells@deformation.transpose(1,2)
        edge_i=edge_index[0].to(device=positions.device,dtype=torch.long)
        edge_j=edge_index[1].to(device=positions.device,dtype=torch.long)
        shifts=edge_shifts.to(device=positions.device,dtype=positions.dtype)
        shift_vectors=torch.einsum("ek,ekl->el",shifts,lat[atom_frame[edge_i]])
        atom_energy=self._sparse_atom_energies(z,pos,edge_i,edge_j,shifts,shift_vectors)
        if self.volume_terms:
            if periodic is None or len(periodic)!=n_frames:
                raise ValueError("forward_frames with a volume basis needs one periodic flag per frame")
            counts=torch.zeros(n_frames,dtype=positions.dtype,device=positions.device).index_add(
                0,atom_frame,torch.ones_like(atom_energy))
            frame_mask=torch.tensor([bool(p) for p in periodic],device=positions.device)
            # Non-periodic frames may have a zero cell: substitute v = 1 before 1/v and ln v so neither
            # the value nor the (masked) gradient becomes inf/NaN, then mask their energy to zero.
            frame_v=torch.linalg.det(lat).abs()/counts
            self._require_positive_volume((frame_v>0)|~frame_mask)
            v=torch.where(frame_mask,frame_v,torch.ones_like(counts))[atom_frame]
            mask=frame_mask[atom_frame]
            atom_energy=atom_energy+torch.where(mask,self._volume_atom_energies(z,v),
                                                torch.zeros_like(atom_energy))
        return torch.zeros(n_frames,dtype=positions.dtype,device=positions.device).index_add(
            0,atom_frame,atom_energy)

    def _sparse_atom_energies(self,z,pos,edge_i,edge_j,shifts,shift_vectors):
        """Per-atom energies of the sparse path; shift_vectors[e] = shifts[e] @ lattice."""
        n=z.numel()
        dr=pos[edge_i]-(pos[edge_j]+shift_vectors)
        dist=torch.linalg.vector_norm(dr,dim=-1)
        zero_shift=(shifts.abs().sum(-1)==0)
        valid=~((edge_i==edge_j)&zero_shift)
        inside=(dist<self.cutoff)&valid
        x=(dist/self.cutoff).clamp(0.0,1.0)
        cutoff_env=0.5*(torch.cos(torch.pi*x)+1.0)
        base_weight=inside.to(pos.dtype)*cutoff_env
        envelope=torch.where(inside,cutoff_env*torch.exp(-dist/self.decay),torch.zeros_like(dist))

        neighbor=self.neighbor_basis(z[edge_j])
        env_contrib=envelope[:,None]*neighbor
        env=torch.zeros((n,self.rank),dtype=pos.dtype,device=pos.device).index_add(0,edge_i,env_contrib)
        base=self.element(z)
        h=base+self.alpha*torch.einsum("ndr,nr->nd",self.low_rank[z],torch.tanh(env))

        gauss=self._gaussian_basis(dist,pos.dtype)
        radial_parts=[h,env]
        if self.radial_scalars:
            density=torch.zeros((n,self.radial_channels),dtype=pos.dtype,device=pos.device)
            density=density.index_add(0,edge_i,gauss*base_weight[:,None])
            radial_parts.append(density)
        if self.radial_species:
            species_contrib=(gauss*base_weight[:,None])[:,:,None]*neighbor[:,None,:]
            species_radial=torch.zeros((n,self.radial_channels,self.rank),dtype=pos.dtype,device=pos.device)
            species_radial=species_radial.index_add(0,edge_i,species_contrib)
            radial_parts.append(species_radial.reshape(n,-1))
        e_rad=self.radial_readout(torch.cat(radial_parts,dim=-1)).squeeze(-1)

        safe_dist=dist.clamp_min(1e-8)
        coeff_base=self.angular_coeff(z[edge_i])
        if self.angular_species_rank:
            center_factor=self.angular_center_species(z[edge_i]).reshape(
                -1,self.radial_channels,self.angular_species_rank
            )
            neighbor_factor=self.angular_neighbor_species(z[edge_j])
            pair_interaction=(center_factor*neighbor_factor[:,None,:]).sum(dim=-1)
            coeff=torch.sigmoid(coeff_base+pair_interaction)
        else:
            coeff=torch.sigmoid(coeff_base)
        pair_scale=base_weight/safe_dist
        weighted=gauss*pair_scale[:,None]*coeff
        moment_contrib=weighted[:,:,None]*dr[:,None,:]
        moments=torch.zeros((n,self.radial_channels,3),dtype=pos.dtype,device=pos.device)
        moments=moments.index_add(0,edge_i,moment_contrib)
        angular_features=[self._gram(moments)]

        if self.angular_quadrupole:
            unit=dr/safe_dist[:,None]
            quad_weight=gauss*base_weight[:,None]*coeff
            eye=torch.eye(3,dtype=pos.dtype,device=pos.device)
            traceless=unit[:,None,:,None]*unit[:,None,None,:]-eye[None,None,:,:]/3.0
            q_contrib=quad_weight[:,:,None,None]*traceless
            q=torch.zeros((n,self.radial_channels,3,3),dtype=pos.dtype,device=pos.device)
            q=q.index_add(0,edge_i,q_contrib)
            angular_features.append(self._quadrupole_gram(q))

        e_ang=self.angular_readout(torch.cat([x.reshape(n,-1) for x in angular_features],dim=-1)).squeeze(-1)
        return e_rad+e_ang+self.atomic_energy[z]

    def forward(self, atomic_numbers, positions, cell, strain=None, pbc=None,
                image_shifts=None, edge_index=None, edge_shifts=None):
        z=atomic_numbers.to(device=positions.device,dtype=torch.long)
        if z.ndim!=1 or positions.shape!=(z.numel(),3):
            raise ValueError("atomic_numbers [N], positions [N,3] required")
        if z.numel()==0: raise ValueError("empty structures are not supported")
        if z.device.type=="cpu" and (int(z.min())<1 or int(z.max())>self.max_z):
            raise ValueError("atomic number out of range")
        if cell.shape!=(3,3): raise ValueError("cell must be [3,3]")
        if (edge_index is None) != (edge_shifts is None):
            raise ValueError("edge_index and edge_shifts must be supplied together")
        if edge_index is not None:
            if edge_index.ndim!=2 or edge_index.shape[0]!=2:
                raise ValueError("edge_index must have shape [2,E]")
            if edge_shifts.shape!=(edge_index.shape[1],3):
                raise ValueError("edge_shifts must have shape [E,3]")
        if strain is not None:
            eye=torch.eye(3,dtype=positions.dtype,device=positions.device)
            deformation=eye+strain
            pos=positions@deformation.T
            lat=cell@deformation.T
        else:
            pos,lat=positions,cell
        if edge_index is not None:
            energy=self._forward_sparse(z,pos,lat,edge_index,edge_shifts)
        else:
            energy=self._forward_dense(z,pos,lat,pbc=pbc,image_shifts=image_shifts)
        if self.volume_terms:
            extra=self._volume_energy(z,lat,pbc)
            if extra is not None:
                energy=energy+extra
        return energy


def model_from_config(config):
    """Build a model from a checkpoint while preserving pre-v0.7 architectures."""
    config=dict(config)
    # Missing flags identify older checkpoint layouts; preserve strict state-dict loading.
    config.setdefault("radial_scalars",False)
    config.setdefault("radial_species",False)
    config.setdefault("angular_quadrupole",False)
    config.setdefault("angular_species_rank",0)
    return APUFInvariant(**config)


VOLUME_GUARDS=("sync","hostside","off")
MIN_CELL_VOLUME=1e-12


def _no_phase(name):
    return nullcontext()


def host_volume_ok(cell):
    """Host-side form of the stress volume guard: |det(cell)| > 1e-12, evaluated on a CPU
    tensor (the cached cell before transfer), so the training step never reads the device."""
    cell=torch.as_tensor(cell)
    if cell.device.type!="cpu":
        raise ValueError("host_volume_ok expects the CPU copy of the cell")
    return bool((torch.linalg.det(cell).abs()>MIN_CELL_VOLUME).item())


def energy_force_stress(model, atomic_numbers, positions, cell, create_graph=True,
                        pbc=None, compute_stress=True, image_shifts=None,
                        edge_index=None, edge_shifts=None, volume_guard="sync",
                        volume_ok=None, phase=None):
    """Energy, forces -dE/dx and stress (1/V) dE/d(eps) from one scalar energy.

    volume_guard selects how a degenerate periodic cell is rejected before dividing by V
    (stage s24 I2; identical E/F/S in every mode):
      sync      (default, v0.7.2 behaviour) reads (V > 1e-12) back from the device;
      hostside  uses `volume_ok`, the same predicate evaluated once on the host when the
                frame was cached (train_apuf.make_cache), so no device read happens here;
      off       skips the check.
    phase, if given, is called as a context manager around "energy_forward",
    "force_derivative" and "stress_derivative" (profiling only; no effect on values).
    """
    if volume_guard not in VOLUME_GUARDS:
        raise ValueError(f"volume_guard must be one of {VOLUME_GUARDS}")
    span=_no_phase if phase is None else phase
    pos=positions.detach().clone().requires_grad_(True)
    eps=torch.zeros((3,3),dtype=pos.dtype,device=pos.device,requires_grad=True)
    eps_sym=0.5*(eps+eps.T)
    model_kwargs={"strain":eps_sym,"pbc":pbc}
    if image_shifts is not None:
        model_kwargs["image_shifts"]=image_shifts
    if edge_index is not None:
        model_kwargs["edge_index"]=edge_index
        model_kwargs["edge_shifts"]=edge_shifts
    with span("energy_forward"):
        energy=model(atomic_numbers,pos,cell,**model_kwargs)
    with span("force_derivative"):
        force=-torch.autograd.grad(energy,pos,create_graph=create_graph,retain_graph=True)[0]
    stress=None
    periodic=any(pbc) if isinstance(pbc,(tuple,list)) else bool(torch.as_tensor(pbc if pbc is not None else [True,True,True]).any())
    if compute_stress and periodic:
        with span("stress_derivative"):
            dEdeps=torch.autograd.grad(energy,eps,create_graph=create_graph,retain_graph=True)[0]
            volume=torch.linalg.det(cell).abs()
            if volume_guard=="sync":
                if not bool((volume>MIN_CELL_VOLUME).detach()): raise ValueError("periodic cell volume must be nonzero")
            elif volume_guard=="hostside":
                if volume_ok is None:
                    raise ValueError("volume_guard='hostside' needs the cached volume_ok flag")
                if not volume_ok: raise ValueError("periodic cell volume must be nonzero")
            stress=0.5*(dEdeps+dEdeps.T)/volume
    return energy,force,stress


def energy_force_stress_batch(model, frames, compute_stress, create_graph=True, volume_guard="sync",
                              phase=None):
    """Batched energy_force_stress over B sparse frames (s24 S3, `--batch-frames`).

    frames: list of cache items (z, pos, cell, pbc, edge_index, edge_shifts, volume_ok).
    compute_stress: list of bools, one per frame. Returns (energies [B], forces list of [N_b,3],
    stresses list of [3,3] or None) with the same per-frame meaning as B calls of
    energy_force_stress: E_b, -dE_b/dx_b and (1/V_b) sym(dE_b/d eps_b) for periodic frames whose
    stress is requested. One forward, one autograd call; no device read except the `sync`
    volume guard, which checks every requested frame at once (one read per update).
    """
    if volume_guard not in VOLUME_GUARDS:
        raise ValueError(f"volume_guard must be one of {VOLUME_GUARDS}")
    if len(frames)!=len(compute_stress) or not frames:
        raise ValueError("one compute_stress flag per frame, at least one frame")
    if any(f["edge_index"] is None for f in frames):
        raise ValueError("the batched path needs the sparse edge list for every frame")
    span=_no_phase if phase is None else phase
    device=frames[0]["pos"].device
    dtype=frames[0]["pos"].dtype
    b=len(frames)
    counts=[int(f["pos"].shape[0]) for f in frames]
    offsets=[0]
    for c in counts[:-1]:
        offsets.append(offsets[-1]+c)
    z=torch.cat([f["z"] for f in frames])
    pos=torch.cat([f["pos"] for f in frames]).detach().requires_grad_(True)
    cells=torch.stack([f["cell"] for f in frames]).to(dtype)
    atom_frame=torch.cat([torch.full((c,),k,dtype=torch.long,device=device) for k,c in enumerate(counts)])
    edge_index=torch.cat([f["edge_index"].to(device=device,dtype=torch.long)+o
                          for f,o in zip(frames,offsets)],dim=1)
    edge_shifts=torch.cat([f["edge_shifts"] for f in frames])
    eps=torch.zeros((b,3,3),dtype=dtype,device=device,requires_grad=True)
    eps_sym=0.5*(eps+eps.transpose(1,2))
    periodic=[any(f["pbc"]) for f in frames]
    wanted=[k for k in range(b) if compute_stress[k] and periodic[k]]
    with span("energy_forward"):
        energies=model.forward_frames(z,pos,cells,eps_sym,atom_frame,edge_index,edge_shifts,b,
                                      periodic=[all(f["pbc"]) for f in frames])
    with span("force_stress_derivative"):
        inputs=[pos,eps] if wanted else [pos]
        grads=torch.autograd.grad(energies.sum(),inputs,create_graph=create_graph,retain_graph=True)
    forces=list(torch.split(-grads[0],counts))
    stresses=[None]*b
    if wanted:
        with span("stress_derivative"):
            volume=torch.linalg.det(cells).abs()
            if volume_guard=="sync":
                if not bool(torch.stack([volume[k]>MIN_CELL_VOLUME for k in wanted]).all().detach()):
                    raise ValueError("periodic cell volume must be nonzero")
            elif volume_guard=="hostside":
                flags=[frames[k].get("volume_ok") for k in wanted]
                if any(v is None for v in flags):
                    raise ValueError("volume_guard='hostside' needs the cached volume_ok flag")
                if not all(flags): raise ValueError("periodic cell volume must be nonzero")
            d=grads[1]
            for k in wanted:
                stresses[k]=0.5*(d[k]+d[k].T)/volume[k]
    return energies,forces,stresses
