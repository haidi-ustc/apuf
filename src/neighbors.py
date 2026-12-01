"""Periodic sparse neighbor-list construction for APUF.

The returned graph is a directed edge list (i <- j) with integer lattice
translations. It includes periodic self-images but excludes only the zero-shift
self edge. Build to cutoff + skin; the model applies the physical cutoff.
"""
from __future__ import annotations
import numpy as np
import torch


NEIGHBOR_BUILDERS=("ase","numpy")
# Enumeration guard for the numpy builder: N^2 x (periodic image count).
MAX_NUMPY_CANDIDATES=2_000_000
# Skin used before v0.7.1, and the floor applied when float32 precision could
# consume a smaller training margin (see precision_safe_skin).
LEGACY_SKIN=0.5
_FLOAT32_UNIT_ROUNDOFF=2.0**-24


def build_neighbor_graph(atoms, cutoff: float, skin: float = 0.5, builder: str = "ase"):
    """Return edge_index [2,E] and edge_shifts [E,3].

    ASE's neighbor_list returns directed (i,j,S) pairs, with displacement
    r_j-r_i+S@cell. APUF uses the opposite vector, but all radial features and
    Gram invariants are unchanged by this global edge-vector sign.

    builder="numpy" uses numpy_neighbor_arrays and routes to ASE whenever that
    builder declines the geometry (non-periodic, degenerate cell, or above the
    candidate cap). Both builders return the same directed (i,j,S) multiset.
    """
    edge_index,edge_shifts,_=build_neighbor_graph_with_info(atoms,cutoff,skin,builder)
    return edge_index,edge_shifts


def build_neighbor_graph_with_info(atoms, cutoff: float, skin: float = 0.5, builder: str = "ase"):
    """As build_neighbor_graph, plus the name of the builder that actually ran."""
    if cutoff <= 0 or skin < 0:
        raise ValueError("cutoff must be positive and skin non-negative")
    if builder not in NEIGHBOR_BUILDERS:
        raise ValueError(f"builder must be one of {NEIGHBOR_BUILDERS}")
    if builder=="numpy":
        result=numpy_neighbor_arrays(
            atoms.positions,atoms.cell.array,atoms.pbc,float(cutoff)+float(skin)
        )
        if result is not None:
            i,j,shifts=result
            edge_index=np.stack((i,j),axis=0)
            return (torch.from_numpy(np.ascontiguousarray(edge_index)),
                    torch.from_numpy(np.ascontiguousarray(shifts.astype(np.int32))),"numpy")
    edge_index,edge_shifts=_ase_neighbor_graph(atoms,cutoff,skin)
    return edge_index,edge_shifts,"ase"


def numpy_builder_plan(positions, cell, pbc, radius, max_candidates=MAX_NUMPY_CANDIDATES):
    """Decide, from geometry alone and before any image/pair allocation, whether
    the numpy builder handles this structure.

    Returns (shell, reason): shell is a length-3 int tuple of image ranges per
    axis (0 on non-periodic axes) or None, and reason names why it declined.
    """
    pbc=np.asarray(pbc,dtype=bool).reshape(3)
    if not pbc.any():
        return None,"non_periodic"
    cell=np.asarray(cell,dtype=np.float64).reshape(3,3)
    if not np.isfinite(cell).all():
        return None,"non_finite_cell"
    norms=np.linalg.norm(cell,axis=1)
    if (norms<=0.0).any():
        # Includes a non-periodic axis with no cell vector; ASE completes it.
        return None,"missing_cell_vector"
    volume=abs(float(np.linalg.det(cell)))
    if volume<=1e-12*float(np.prod(norms)):
        return None,"degenerate_cell"
    shell=[0,0,0]
    images=1
    for k in range(3):
        if not pbc[k]:
            continue
        a,b=cell[(k+1)%3],cell[(k+2)%3]
        spacing=volume/float(np.linalg.norm(np.cross(a,b)))
        # Wrapped fractional differences lie in (-1,1), so |S_k| <= ceil(r/h_k).
        # floor(.)+1 >= ceil(.), with a 1e-6 guard against r/h_k rounding.
        shell[k]=int(np.floor(radius/spacing+1e-6))+1
        images*=2*shell[k]+1
    n=int(np.asarray(positions).shape[0])
    if n*n*images>max_candidates:
        return None,"candidate_cap"
    return tuple(shell),None


def numpy_neighbor_arrays(positions, cell, pbc, radius, max_candidates=MAX_NUMPY_CANDIDATES):
    """Exact periodic neighbour list by image-shell enumeration (numpy only).

    Returns int64 arrays (i, j, S) of every directed pair with
    |r_j - r_i + S@cell| < radius, excluding only (i == j, S == 0), sorted
    lexicographically by (i, j, S). S is in the caller's coordinate convention
    (positions need not be wrapped). Returns None when numpy_builder_plan
    declines the geometry; the caller must then use ASE.

    The final inclusion test evaluates the distance with the same expression
    and strict inequality as ase.neighborlist.primitive_neighbor_list, so the
    two builders agree at the boundary as well as in the interior.
    """
    shell,_reason=numpy_builder_plan(positions,cell,pbc,radius,max_candidates)
    if shell is None:
        return None
    pos=np.asarray(positions,dtype=np.float64).reshape(-1,3)
    cell=np.asarray(cell,dtype=np.float64).reshape(3,3)
    pbc=np.asarray(pbc,dtype=bool).reshape(3)
    n=pos.shape[0]
    frac=np.linalg.solve(cell.T,pos.T).T
    offset=np.zeros((n,3),dtype=np.int64)
    offset[:,pbc]=np.floor(frac[:,pbc]).astype(np.int64)
    wrapped=frac-offset
    ranges=[np.arange(-shell[k],shell[k]+1,dtype=np.int64) for k in range(3)]
    images=np.stack(np.meshgrid(*ranges,indexing="ij"),axis=-1).reshape(-1,3)
    # Coarse prefilter in wrapped coordinates (superset; never decides inclusion).
    # |p + q|^2 = |p|^2 + 2 p.q + |q|^2 with p = w_j - w_i, q = image; the
    # expansion's rounding (~1e-13 A^2 here) is far inside the 1e-6 margin.
    wrapped_cart=wrapped@cell
    image_cart=images.astype(np.float64)@cell
    pair=(wrapped_cart[None,:,:]-wrapped_cart[:,None,:]).reshape(-1,3)
    d2=((pair*pair).sum(axis=1)[:,None]+2.0*(pair@image_cart.T)
        +(image_cart*image_cart).sum(axis=1)[None,:])
    coarse=d2<(radius*(1.0+1e-6)+1e-6)**2
    pp,ss=np.nonzero(coarse)
    ii,jj=pp//n,pp%n
    # r_j - r_i + S_orig@cell == w_j - w_i + S_w@cell with S_orig = S_w + off_i - off_j.
    shifts=images[ss]+offset[ii]-offset[jj]
    # Exact test, same arithmetic as ASE primitive_neighbor_list.
    dvec=pos[jj]-pos[ii]+shifts.dot(cell)
    dist=np.sqrt(np.sum(dvec*dvec,axis=1))
    keep=(dist<radius)&~((ii==jj)&np.all(shifts==0,axis=1))
    ii,jj,shifts=ii[keep].astype(np.int64),jj[keep].astype(np.int64),shifts[keep]
    order=np.lexsort((shifts[:,2],shifts[:,1],shifts[:,0],jj,ii))
    return ii[order],jj[order],shifts[order]


def float32_distance_error_bound(positions, cell, pbc, reach):
    """Upper bound (Angstrom) on |d32 - d64| for edges of length <= reach.

    d32 is the distance the model recomputes from float32 positions/cell as
    pos_i - (pos_j + S@lat) under IEEE float32; d64 is the float64 distance a
    builder used to select the edge. Per component the float32 evaluation
    makes at most ~6 roundings of terms bounded by
    T_c = |r_i| + |r_j| + sum_k |S_k||a_kc|; 8u is used for slack.
    This does NOT cover TF32 matmuls on CUDA (unit roundoff 2^-11).
    """
    pos=np.asarray(positions,dtype=np.float64).reshape(-1,3)
    cell=np.asarray(cell,dtype=np.float64).reshape(3,3)
    pbc=np.asarray(pbc,dtype=bool).reshape(3)
    u=_FLOAT32_UNIT_ROUNDOFF
    if pos.shape[0]==0:
        return 0.0
    pos_mag=float(np.abs(pos).max())
    spread=float(np.linalg.norm(pos.max(axis=0)-pos.min(axis=0)))
    smax=np.zeros(3)
    if pbc.any():
        volume=abs(float(np.linalg.det(cell)))
        for k in range(3):
            if not pbc[k]:
                continue
            cross=float(np.linalg.norm(np.cross(cell[(k+1)%3],cell[(k+2)%3])))
            if volume<=0.0 or cross<=0.0:
                return float("inf")
            # S@cell = d - (r_j - r_i), so |S_k| h_k <= reach + spread (+1 slack).
            smax[k]=np.floor((reach+spread)/(volume/cross))+1.0
    term=2.0*pos_mag+(smax[:,None]*np.abs(cell)).sum(axis=0)
    return float(np.sqrt(3.0)*8.0*u*term.max()+3.0*u*reach)


def precision_safe_skin(positions, cell, pbc, cutoff, skin, legacy_skin=LEGACY_SKIN):
    """Return (skin_used, escalated) for one training structure.

    A small training skin is a margin, not a proof: an edge whose float64
    distance lies just outside cutoff+skin can recompute inside the cutoff in
    float32 when coordinates are large. If the float32 error bound could use
    more than half of the requested skin, fall back to max(legacy skin, 2x
    bound) for that structure. A larger skin only adds edges that the model
    masks to exactly zero, so this never changes the result.
    """
    bound=float32_distance_error_bound(positions,cell,pbc,float(cutoff)+float(skin))
    if bound<=0.5*float(skin):
        return float(skin),False
    return max(float(skin),float(legacy_skin),2.0*bound),True


def edge_rows(edge_index, edge_shifts):
    """Sorted [E,5] int64 rows (i, j, Sx, Sy, Sz) for multiset comparison."""
    ei=np.asarray(edge_index,dtype=np.int64).reshape(2,-1)
    sh=np.asarray(edge_shifts).reshape(-1,3).astype(np.int64)
    rows=np.concatenate((ei.T,sh),axis=1)
    if rows.shape[0]==0:
        return rows
    order=np.lexsort(rows.T[::-1])
    return rows[order]


def _ase_neighbor_graph(atoms, cutoff: float, skin: float):
    try:
        from ase.neighborlist import neighbor_list
    except ImportError as exc:
        raise RuntimeError("ASE is required to build sparse APUF neighbor lists") from exc
    i, j, shifts = neighbor_list(
        "ijS", atoms, float(cutoff + skin), self_interaction=True
    )
    i=np.asarray(i,dtype=np.int64)
    j=np.asarray(j,dtype=np.int64)
    shifts=np.asarray(shifts,dtype=np.int32).reshape(-1,3)
    zero_self=(i==j)&np.all(shifts==0,axis=1)
    keep=~zero_self
    edge_index=np.stack((i[keep],j[keep]),axis=0)
    edge_shifts=shifts[keep]
    return torch.from_numpy(edge_index.copy()),torch.from_numpy(edge_shifts.copy())


def dense_reference_graph(positions, cell, cutoff, image_shifts, skin=0.0):
    """Small-system reference builder used by tests/benchmarks, not production."""
    pos=torch.as_tensor(positions)
    lat=torch.as_tensor(cell,dtype=pos.dtype,device=pos.device)
    shifts=torch.as_tensor(image_shifts,dtype=pos.dtype,device=pos.device)
    n=pos.shape[0]
    ii=torch.arange(n,device=pos.device).repeat_interleave(n*len(shifts))
    jj=torch.arange(n,device=pos.device).repeat_interleave(len(shifts)).repeat(n)
    ss=shifts.repeat(n*n,1)
    dr=pos[ii]-(pos[jj]+ss@lat)
    d=torch.linalg.vector_norm(dr,dim=-1)
    zero=ss.abs().sum(-1)==0
    keep=(d<float(cutoff+skin))&(~((ii==jj)&zero))
    edge_index=torch.stack((ii[keep],jj[keep]),dim=0)
    return edge_index,ss[keep]


class CachedNeighborGraph:
    """Skin-based ASE neighbor cache for repeated inference/MD calculator calls.

    The graph is rebuilt if atom count, PBC, cell, or any Cartesian position
    changes by more than skin/2 from the reference configuration. Comparing
    unwrapped Cartesian positions is conservative: wrapping across a cell
    boundary may trigger an unnecessary rebuild, but cannot leave stale edges.
    """
    def __init__(self, cutoff: float, skin: float = 0.5):
        if cutoff <= 0 or skin < 0:
            raise ValueError("cutoff must be positive and skin non-negative")
        self.cutoff=float(cutoff)
        self.skin=float(skin)
        self._positions=None
        self._cell=None
        self._pbc=None
        self._natoms=None
        self._graph=None
        self.rebuild_count=0
        self.build_seconds=0.0

    def get(self, atoms):
        import time
        positions=np.asarray(atoms.positions,dtype=np.float64)
        cell=np.asarray(atoms.cell.array,dtype=np.float64)
        pbc=np.asarray(atoms.pbc,dtype=bool)
        rebuild=self._graph is None or self._natoms!=len(atoms)
        if not rebuild:
            rebuild = (not np.array_equal(pbc,self._pbc) or
                       not np.allclose(cell,self._cell,rtol=0.0,atol=1e-12))
        if not rebuild and self.skin>0:
            max_disp=float(np.linalg.norm(positions-self._positions,axis=1).max(initial=0.0))
            rebuild=max_disp>0.5*self.skin
        elif not rebuild and self.skin==0:
            rebuild=not np.array_equal(positions,self._positions)
        if rebuild:
            t=time.perf_counter()
            self._graph=build_neighbor_graph(atoms,self.cutoff,self.skin)
            self.build_seconds+=time.perf_counter()-t
            self.rebuild_count+=1
            self._positions=positions.copy()
            self._cell=cell.copy()
            self._pbc=pbc.copy()
            self._natoms=len(atoms)
        return self._graph
