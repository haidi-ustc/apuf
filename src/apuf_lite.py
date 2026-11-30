"""Small, deterministic reference implementation of LECER.

Pure Python; no third-party dependencies. This is a mathematical prototype,
not a production-quality ML interatomic potential.
"""
from __future__ import annotations
from math import cos, exp, pi, sqrt, tanh
from typing import Sequence

Vec = Sequence[float]

# Deterministic illustrative parameters. Replace with learned tensors in training.
ELEMENTS = (1, 6, 8, 14, 26, 28, 29, 79)
RANK = 3
CUTOFF = 4.5
LENGTH = 1.7
ALPHA = 0.35

def _dot(a: Vec, b: Vec) -> float:
    return sum(x*y for x, y in zip(a, b))

def _sub(a: Vec, b: Vec):
    return tuple(x-y for x, y in zip(a, b))

def _norm(a: Vec) -> float:
    return sqrt(_dot(a, a))

def cutoff(r: float, rc: float = CUTOFF) -> float:
    """C1 cosine cutoff: value and first derivative vanish at rc."""
    if r >= rc:
        return 0.0
    if r <= 0.0:
        return 1.0
    return 0.5 * (cos(pi*r/rc) + 1.0)

def elem_base(z: int) -> float:
    # Deterministic bounded scalar embedding for the toy model.
    return 0.03 * ((z % 11) - 5)

def neighbor_basis(z: int, a: int) -> float:
    # Fixed low-rank basis; a learned implementation would train this table.
    return 0.15 * (((z * (a + 3) + 7*a) % 13) - 6)

def element_projection(z: int, a: int) -> float:
    return 0.12 * (((z * (a + 5) + 3*a + 2) % 17) - 8)

def environment_descriptor(
    positions: Sequence[Vec],
    atomic_numbers: Sequence[int],
    i: int,
    rc: float = CUTOFF,
):
    """Distance-only descriptor; invariant under rigid motions."""
    s = [0.0] * RANK
    ri = positions[i]
    for j, rj in enumerate(positions):
        if i == j:
            continue
        r = _norm(_sub(ri, rj))
        w = cutoff(r, rc) * exp(-r / LENGTH)
        for a in range(RANK):
            s[a] += w * neighbor_basis(atomic_numbers[j], a)
    return tuple(s)

def atomic_energy(
    positions: Sequence[Vec],
    atomic_numbers: Sequence[int],
    i: int,
    alpha: float = ALPHA,
):
    s = environment_descriptor(positions, atomic_numbers, i)
    response = sum(
        element_projection(atomic_numbers[i], a) * tanh(s[a])
        for a in range(RANK)
    )
    # Baseline + low-rank environment-conditioned residual.
    return elem_base(atomic_numbers[i]) + alpha * response

def energy(
    positions: Sequence[Vec],
    atomic_numbers: Sequence[int],
    alpha: float = ALPHA,
) -> float:
    if len(positions) != len(atomic_numbers):
        raise ValueError("positions and atomic_numbers must have equal length")
    if not positions:
        return 0.0
    dim = len(positions[0])
    if any(len(p) != dim for p in positions):
        raise ValueError("all positions must have the same dimension")
    return sum(atomic_energy(positions, atomic_numbers, i, alpha)
               for i in range(len(positions)))

def finite_difference_forces(
    positions: Sequence[Vec],
    atomic_numbers: Sequence[int],
    step: float = 1e-5,
):
    """Numerical diagnostic only: F = -dE/dr by central differences."""
    out = []
    for i, p in enumerate(positions):
        fi = []
        for k in range(len(p)):
            plus = [list(x) for x in positions]
            minus = [list(x) for x in positions]
            plus[i][k] += step
            minus[i][k] -= step
            ep = energy(plus, atomic_numbers)
            em = energy(minus, atomic_numbers)
            fi.append(-(ep-em)/(2.0*step))
        out.append(tuple(fi))
    return out


def _deform_positions(positions, F):
    """Apply deformation gradient to row-vector coordinates."""
    return [tuple(sum(F[a][b] * x[b] for b in range(3)) for a in range(3)) for x in positions]

def _det3(m):
    return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))

def finite_difference_stress(positions, atomic_numbers, cell, step=1e-5):
    """Tensile-positive symmetric stress diagnostic: sym(dE/dF)/V at F=I.

    This is a non-periodic toy diagnostic, not a production periodic stress.
    """
    if len(cell)!=3 or any(len(row)!=3 for row in cell): raise ValueError('cell must be 3x3')
    volume=abs(_det3(cell))
    if volume<=1e-12: raise ValueError('cell volume must be positive')
    deriv=[[0.0]*3 for _ in range(3)]
    for a in range(3):
      for b in range(3):
        Fp=[[float(i==j) for j in range(3)] for i in range(3)]
        Fm=[[float(i==j) for j in range(3)] for i in range(3)]
        Fp[a][b]+=step; Fm[a][b]-=step
        ep=energy(_deform_positions(positions,Fp),atomic_numbers)
        em=energy(_deform_positions(positions,Fm),atomic_numbers)
        deriv[a][b]=(ep-em)/(2*step*volume)
    return tuple(tuple(0.5*(deriv[a][b]+deriv[b][a]) for b in range(3)) for a in range(3))
