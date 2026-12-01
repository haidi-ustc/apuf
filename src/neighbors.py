"""Periodic sparse neighbor-list construction for APUF.

The returned graph is a directed edge list (i <- j) with integer lattice
translations. It includes periodic self-images but excludes only the zero-shift
self edge. Build to cutoff + skin; the model applies the physical cutoff.
"""
from __future__ import annotations
import numpy as np
import torch


def build_neighbor_graph(atoms, cutoff: float, skin: float = 0.5):
    """Return edge_index [2,E] and edge_shifts [E,3] from ASE.

    ASE's neighbor_list returns directed (i,j,S) pairs, with displacement
    r_j-r_i+S@cell. APUF uses the opposite vector, but all radial features and
    Gram invariants are unchanged by this global edge-vector sign.
    """
    if cutoff <= 0 or skin < 0:
        raise ValueError("cutoff must be positive and skin non-negative")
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
