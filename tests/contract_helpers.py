"""Small CPU fixtures shared by the stage s15 unittest discovery modules."""
from contextlib import contextmanager
from itertools import product
from pathlib import Path
import unittest

import numpy as np
import torch
from ase import Atoms
from ase.io import write

from src.apuf_invariant import APUFInvariant, energy_force_stress
from src.neighbors import build_neighbor_graph, dense_reference_graph, edge_rows


RC = 3.0


def small_model(seed, cutoff=RC):
    # Exercise all descriptor channels. Preserve the runner's CPU RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return APUFInvariant(max_z=8, hidden=8, rank=2, radial_channels=2,
                             cutoff=cutoff).double().eval()


def structure(seed, kind="skew", count=4):
    rng = np.random.default_rng(seed)
    cell = np.diag(rng.uniform([2.6, 3.2, 3.4], [2.8, 3.6, 3.8]))
    if kind != "orthogonal":
        cell[1, 0], cell[2, 0], cell[2, 1] = rng.uniform(-1.1, 1.1, 3)
    frac = rng.random((count, 3))
    if count >= 2:
        # A mixed-species bond across the first face in every fixture.
        frac[0] = rng.uniform(0.08, 0.16, 3)
        frac[1] = frac[0] + [0.70, 0.07, 0.08]
    numbers = rng.choice([1, 3, 8], count)
    if count >= 2:
        numbers[:2] = [3, 8]
    return Atoms(numbers=numbers, scaled_positions=frac, cell=cell,
                 pbc=[True, kind != "partial", True])


def geometry(seed, atoms, cutoff=RC):
    return dict(seed=seed, cutoff=cutoff, cell=atoms.cell.array.tolist(),
                positions=atoms.positions.tolist(), numbers=atoms.numbers.tolist(),
                pbc=atoms.pbc.tolist())


def retain_failure(test, seed, frames, cutoff):
    directory = Path(__file__).resolve().parents[1] / "results" / "test_failures"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{test}-{seed}.extxyz"
    for index, atoms in enumerate(frames):
        frame = atoms.copy()
        # extxyz position columns use eight decimals; preserve sub-clamp probes too.
        frame.info.update(seed=seed, cutoff=cutoff, positions_float64=frame.positions.copy())
        write(str(path), frame, format="extxyz", append=(index > 0))
    return path


class ContractCase(unittest.TestCase):
    @contextmanager
    def case(self, seed, atoms, cutoff=RC, related=(), **details):
        with self.subTest(**geometry(seed, atoms, cutoff), **details):
            try:
                yield
            except AssertionError as exc:
                path = retain_failure(self._testMethodName, seed, (atoms, *related), cutoff)
                raise AssertionError(f"{exc} (seed={seed}, geometry={path})") from exc


def reference(atoms, radius, dtype=torch.float64):
    # For |d| < r, |(d @ inv(H))_k| <= r * |inv(H)[:, k]|.
    # Include the atom-to-atom fractional span, also for unwrapped inputs.
    inv = np.linalg.inv(atoms.cell.array)
    span = np.ptp(atoms.positions @ inv, axis=0)
    shell = np.ceil(span + radius * np.linalg.norm(inv, axis=0)).astype(int)
    axes = [range(-k, k + 1) if p else (0,) for k, p in zip(shell, atoms.pbc)]
    shifts = list(product(*axes))
    return dense_reference_graph(torch.as_tensor(atoms.positions, dtype=dtype),
                                 atoms.cell.array, radius, shifts)


def rows(graph):
    return {tuple(row) for row in edge_rows(*graph).tolist()}


def evaluate(model, atoms, graph=None, dense=False):
    kwargs = {}
    if not dense:
        if graph is None:
            graph = build_neighbor_graph(atoms, model.cutoff, skin=0.0)
        kwargs = dict(edge_index=graph[0], edge_shifts=graph[1])
    values = energy_force_stress(model, torch.as_tensor(atoms.numbers),
                                 torch.as_tensor(atoms.positions),
                                 torch.as_tensor(atoms.cell.array),
                                 create_graph=False, pbc=atoms.pbc, **kwargs)
    return tuple(value.detach() for value in values)


INVARIANCE_ATOL = (1e-12, 1e-11, 1e-12)
# Independent descriptor implementations, with different contraction/reduction orders.
PARITY_TOL = (1e-10, 2e-9, 2e-9)


def assert_efs(actual, expected, atol=INVARIANCE_ATOL, rtol=(0., 0., 0.)):
    for value, target, absolute, relative in zip(actual, expected, atol, rtol):
        torch.testing.assert_close(value, target, atol=absolute, rtol=relative)


def single_thread(test_class):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    test_class.addClassCleanup(torch.set_num_threads, previous)
