"""Differentiable periodic LECER prototype.

Energy is the only learned scalar output. Forces and stress are derivatives
of this same energy. Dense all-pairs/images are used for clarity in this
prototype; replace with a complete, strain-consistent neighbor list for scale.
"""
from __future__ import annotations

from itertools import product
from typing import Iterable

import torch
from torch import nn


class PeriodicLECER(nn.Module):
    def __init__(
        self,
        max_z: int = 118,
        hidden: int = 32,
        rank: int = 4,
        cutoff: float = 4.5,
        decay: float = 1.7,
        image_range: int = 1,
        alpha: float = 0.25,
    ):
        super().__init__()
        if rank < 1 or hidden < rank:
            raise ValueError("require rank >= 1 and hidden >= rank")
        self.max_z = max_z
        self.rank = rank
        self.cutoff_radius = float(cutoff)
        self.decay = float(decay)
        self.image_range = int(image_range)
        self.alpha = float(alpha)

        self.element = nn.Embedding(max_z + 1, hidden)
        self.neighbor_basis = nn.Embedding(max_z + 1, rank)
        self.low_rank = nn.Parameter(torch.empty(max_z + 1, hidden, rank))
        nn.init.normal_(self.element.weight, std=0.08)
        nn.init.normal_(self.neighbor_basis.weight, std=0.08)
        nn.init.normal_(self.low_rank, std=0.02)

        self.energy_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        shifts = list(product(
            range(-self.image_range, self.image_range + 1), repeat=3
        ))
        self.register_buffer(
            "image_shifts",
            torch.tensor(shifts, dtype=torch.get_default_dtype()),
            persistent=False,
        )

    def _strain_geometry(self, positions, cell, strain):
        if strain is None:
            return positions, cell
        eye = torch.eye(3, dtype=positions.dtype, device=positions.device)
        deformation = eye + strain
        # Row-vector convention: r' = r F^T; lattice rows transform likewise.
        return positions @ deformation.T, cell @ deformation.T

    def forward(self, atomic_numbers, positions, cell, strain=None):
        """Return one total energy for one periodic structure.

        positions: [N,3], cell: [3,3] with lattice vectors in rows.
        strain: [3,3] infinitesimal strain variable (usually symmetric).
        """
        z = atomic_numbers.to(dtype=torch.long, device=positions.device)
        if z.ndim != 1 or positions.ndim != 2 or positions.shape != (z.numel(), 3):
            raise ValueError("expected atomic_numbers [N], positions [N,3]")
        if z.numel() == 0:
            raise ValueError("empty structures are not supported")
        if int(z.min()) < 1 or int(z.max()) > self.max_z:
            raise ValueError(f"atomic number must be in [1,{self.max_z}]")
        if cell.shape != (3, 3):
            raise ValueError("cell must be [3,3]")

        pos, lat = self._strain_geometry(positions, cell, strain)
        n = z.numel()
        shifts = self.image_shifts.to(dtype=pos.dtype, device=pos.device)
        image_vectors = shifts @ lat  # [S,3]

        # dr[i,j,s] = r_i - (r_j + image_s)
        dr = pos[:, None, None, :] - pos[None, :, None, :] - image_vectors[None, None, :, :]
        dist = torch.linalg.vector_norm(dr, dim=-1)  # [N,N,S]

        # Exclude only the zero-shift self interaction; retain periodic self images.
        zero_shift = (shifts.abs().sum(dim=-1) == 0)
        self_pair = torch.eye(n, dtype=torch.bool, device=pos.device)
        excluded = self_pair[:, :, None] & zero_shift[None, None, :]
        inside = (dist < self.cutoff_radius) & (~excluded)

        x = (dist / self.cutoff_radius).clamp(min=0.0, max=1.0)
        envelope = 0.5 * (torch.cos(torch.pi * x) + 1.0)
        radial = envelope * torch.exp(-dist / self.decay)
        radial = torch.where(inside, radial, torch.zeros_like(radial))

        # Sum over periodic images, then over neighbor atoms.
        pair_weight = radial.sum(dim=-1)  # [N,N]
        basis = self.neighbor_basis(z)    # [N,rank]
        env = pair_weight @ basis         # [N,rank]

        base = self.element(z)            # [N,hidden]
        modulation = torch.einsum(
            "ndr,nr->nd", self.low_rank[z], torch.tanh(env)
        )
        h = base + self.alpha * modulation
        atomic_energy = self.energy_head(h).squeeze(-1)
        return atomic_energy.sum()


def energy_force_stress(model, atomic_numbers, positions, cell, create_graph=True):
    """Compute E, F, sigma from the same scalar energy.

    Tensile-positive convention:
      sigma = (1/V) dE((I+eps)R, (I+eps)H)/d eps at eps=0.
    The strain is symmetrized. This is a differentiable periodic prototype.
    """
    pos = positions.detach().clone().requires_grad_(True)
    eps = torch.zeros(
        (3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True
    )
    eps_sym = 0.5 * (eps + eps.T)
    energy = model(atomic_numbers, pos, cell, strain=eps_sym)

    force = -torch.autograd.grad(
        energy, pos, create_graph=create_graph, retain_graph=True
    )[0]

    dE_deps = torch.autograd.grad(
        energy, eps, create_graph=create_graph, retain_graph=True
    )[0]
    volume = torch.linalg.det(cell).abs()
    if not bool((volume > 1e-12).detach()):
        raise ValueError("cell volume must be nonzero")
    stress = 0.5 * (dE_deps + dE_deps.T) / volume
    return energy, force, stress


def _masked_mse(pred, target, mask=None):
    if target is None:
        return None
    target = torch.as_tensor(target, dtype=pred.dtype, device=pred.device)
    if mask is None:
        return torch.mean((pred - target) ** 2)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=pred.device)
    if mask.ndim < pred.ndim:
        while mask.ndim < pred.ndim:
            mask = mask.unsqueeze(-1)
    mask = mask.expand_as(pred)
    if not bool(mask.any()):
        return None
    return ((pred - target) ** 2)[mask].mean()


def joint_training_step(
    model,
    optimizer,
    structures: Iterable[dict],
    lambda_energy=1.0,
    lambda_force=1.0,
    lambda_stress=1.0,
):
    """One optimizer step over a list of structures.

    Each dict contains atomic_numbers, positions, cell and optional energy,
    forces, stress plus optional *_mask keys. Missing labels are skipped.
    """
    optimizer.zero_grad(set_to_none=True)
    terms = {"energy": [], "force": [], "stress": []}

    for sample in structures:
        z = sample["atomic_numbers"]
        pos = sample["positions"]
        cell = sample["cell"]
        e, f, s = energy_force_stress(model, z, pos, cell, create_graph=True)

        le = _masked_mse(e.reshape(1), sample.get("energy"),
                         sample.get("energy_mask"))
        lf = _masked_mse(f, sample.get("forces"), sample.get("force_mask"))
        ls = _masked_mse(s, sample.get("stress"), sample.get("stress_mask"))

        if le is not None:
            terms["energy"].append(le)
        if lf is not None:
            terms["force"].append(lf)
        if ls is not None:
            terms["stress"].append(ls)

    zero = next(model.parameters()).sum() * 0.0
    means = {
        key: (torch.stack(values).mean() if values else zero)
        for key, values in terms.items()
    }
    loss = (
        lambda_energy * means["energy"]
        + lambda_force * means["force"]
        + lambda_stress * means["stress"]
    )
    if not loss.requires_grad:
        raise RuntimeError("loss has no gradient path to model parameters")
    loss.backward()
    optimizer.step()

    return {
        "loss": float(loss.detach()),
        "loss_energy": float(means["energy"].detach()),
        "loss_force": float(means["force"].detach()),
        "loss_stress": float(means["stress"].detach()),
    }
