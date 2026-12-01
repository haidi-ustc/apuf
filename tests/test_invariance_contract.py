"""PLAN §5.2. Test the full sparse descriptor and its Cartesian derivatives."""
import unittest

import numpy as np
import torch

from contract_helpers import (RC, assert_efs, evaluate, geometry, rows, single_thread,
                              small_model, structure)
from src.neighbors import build_neighbor_graph


class InvarianceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        single_thread(cls)
        cls.cases = []
        for index in range(5):
            seed = 15200 + index
            model = small_model(seed)
            atoms = structure(seed, count=2 + index)
            try:
                graph = build_neighbor_graph(atoms, RC, skin=0)
                baseline = evaluate(model, atoms, graph)
            except Exception as exc:
                raise RuntimeError(geometry(seed, atoms)) from exc
            cls.cases.append((seed, model, atoms, graph, baseline))

    def test_translation(self):
        for seed, model, atoms, _, baseline in self.cases:
            shift = np.random.default_rng(seed).uniform(-4, 4, size=3)
            with self.subTest(**geometry(seed, atoms), translation=shift.tolist()):
                moved = atoms.copy()
                moved.translate(shift)
                assert_efs(evaluate(model, moved), baseline)

    def check_orthogonal(self, determinant):
        for seed, model, atoms, _, (energy, force, stress) in self.cases:
            q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
            q[:, 0] *= determinant * np.sign(np.linalg.det(q))
            with self.subTest(**geometry(seed, atoms), Q=q.tolist()):
                self.assertAlmostEqual(np.linalg.det(q), determinant, places=12)
                moved = atoms.copy()
                moved.set_cell(atoms.cell.array @ q.T)
                moved.positions[:] = atoms.positions @ q.T
                matrix = torch.from_numpy(q)
                assert_efs(evaluate(model, moved),
                           (energy, force @ matrix.T, matrix @ stress @ matrix.T))

    def test_rotation(self):
        self.check_orthogonal(1)

    def test_reflection(self):
        self.check_orthogonal(-1)

    def test_atom_permutation(self):
        for seed, model, atoms, _, (energy, force, stress) in self.cases:
            order = np.random.default_rng(seed).permutation(len(atoms))
            if np.array_equal(order, np.arange(len(atoms))):
                order = order[::-1].copy()
            with self.subTest(**geometry(seed, atoms), order=order.tolist()):
                assert_efs(evaluate(model, atoms[order]), (energy, force[order], stress))

    def test_neighbor_permutation(self):
        for seed, model, atoms, (ei, es), baseline in self.cases:
            order = np.random.default_rng(seed).permutation(ei.shape[1])
            if np.array_equal(order, np.arange(len(order))):
                order = order[::-1].copy()
            with self.subTest(**geometry(seed, atoms), order=order.tolist()):
                assert_efs(evaluate(model, atoms, (ei[:, order], es[order])), baseline)

    def test_lattice_basis(self):
        # General shear and orientation reversal, plus a literal fixed-fraction
        # case on the invariant plane f_x = f_y of the row swap.
        shear = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        swap = np.eye(3, dtype=int)[[1, 0, 2]]
        for seed, model, atoms, graph, baseline in self.cases:
            for u, fixed_fractions in ((shear, False), (swap, False), (swap, True)):
                original = atoms.copy()
                if fixed_fractions:
                    frac = original.get_scaled_positions(wrap=False)
                    frac[:, 1] = frac[:, 0]
                    original.set_scaled_positions(frac)
                with self.subTest(**geometry(seed, original), U=u.tolist(), fixed=fixed_fractions):
                    old_graph = build_neighbor_graph(original, RC, skin=0) if fixed_fractions else graph
                    expected_values = evaluate(model, original, old_graph) if fixed_fractions else baseline
                    moved = original.copy()
                    moved.set_cell(u @ original.cell.array, scale_atoms=fixed_fractions)
                    inv = np.rint(np.linalg.inv(u)).astype(int)
                    expected = {(i, j, *tuple(s @ inv)) for i, j, *s in rows(old_graph)}
                    rebuilt = build_neighbor_graph(moved, RC, skin=0)
                    self.assertNotEqual(expected, rows(old_graph))
                    self.assertSetEqual(rows(rebuilt), expected)
                    assert_efs(evaluate(model, moved, rebuilt), expected_values)

    def test_coincident(self):
        """Distinct coincident atoms are included. Clamped denominators give finite E/F/σ."""
        for seed, model, atoms, _, _ in self.cases:
            for distance in (1e-6, 0.0):
                moved = atoms.copy()
                moved.positions[1] = moved.positions[0] + [distance, 0, 0]
                with self.subTest(**geometry(seed, moved), separation=distance):
                    graph = build_neighbor_graph(moved, RC, skin=0)
                    self.assertIn((0, 1, 0, 0, 0), rows(graph))
                    for dense in (False, True):
                        with self.subTest(dense=dense):
                            for value in evaluate(model, moved, graph, dense=dense):
                                self.assertTrue(torch.isfinite(value).all())
