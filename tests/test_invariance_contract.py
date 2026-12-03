"""PLAN §5.2. Test the full sparse descriptor and its Cartesian derivatives."""

import math

import numpy as np
import torch

from contract_helpers import (ContractCase, INVARIANCE_ATOL, RC, assert_efs, evaluate,
                              retain_failure, rows, single_thread, small_model, structure,
                              contract_model)
from src.neighbors import build_neighbor_graph


class InvarianceContract(ContractCase):
    @classmethod
    def setUpClass(cls):
        single_thread(cls)
        cls.cases = []
        for index in range(5):
            seed = 15200 + index
            model = contract_model(seed)
            atoms = structure(seed, count=2 + index)
            try:
                graph = build_neighbor_graph(atoms, RC, skin=0)
                baseline = evaluate(model, atoms, graph)
            except Exception as exc:
                path = retain_failure("setUpClass", seed, [atoms], RC)
                raise RuntimeError(f"seed={seed}, geometry={path}") from exc
            cls.cases.append((seed, model, atoms, graph, baseline))

    def test_translation(self):
        for seed, model, atoms, _, baseline in self.cases:
            shift = np.random.default_rng(seed).uniform(-4, 4, size=3)
            moved = atoms.copy()
            moved.translate(shift)
            with self.case(seed, moved, related=(atoms,), translation=shift.tolist()):
                assert_efs(evaluate(model, moved), baseline)

    def check_orthogonal(self, determinant):
        for seed, model, atoms, _, (energy, force, stress) in self.cases:
            q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
            q[:, 0] *= determinant * np.sign(np.linalg.det(q))
            moved = atoms.copy()
            moved.set_cell(atoms.cell.array @ q.T)
            moved.positions[:] = atoms.positions @ q.T
            with self.case(seed, moved, related=(atoms,), Q=q.tolist()):
                self.assertAlmostEqual(np.linalg.det(q), determinant, places=12)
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
            moved = atoms[order]
            with self.case(seed, moved, related=(atoms,), order=order.tolist()):
                assert_efs(evaluate(model, moved), (energy, force[order], stress))

    def test_neighbor_permutation(self):
        for seed, model, atoms, (ei, es), baseline in self.cases:
            order = np.random.default_rng(seed).permutation(ei.shape[1])
            if np.array_equal(order, np.arange(len(order))):
                order = order[::-1].copy()
            with self.case(seed, atoms, order=order.tolist()):
                assert_efs(evaluate(model, atoms, (ei[:, order], es[order])), baseline)

    def test_lattice_basis(self):
        """Shear distinguishes U from its inverse. Reversing handedness tests |det H| in stress."""
        shear = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        for seed, model, atoms, graph, baseline in self.cases:
            for sign in (1, -1):
                u = shear.copy()
                u[2, 2] = sign
                moved = atoms.copy()
                moved.set_cell(u @ atoms.cell.array, scale_atoms=False)
                with self.case(seed, moved, related=(atoms,), U=u.tolist()):
                    inv = np.rint(np.linalg.inv(u)).astype(int)
                    expected = {(i, j, *tuple(s @ inv)) for i, j, *s in rows(graph)}
                    wrong = {(i, j, *tuple(s @ u)) for i, j, *s in rows(graph)}
                    self.assertNotEqual(expected, wrong)
                    self.assertNotEqual(expected, rows(graph))
                    rebuilt = build_neighbor_graph(moved, RC, skin=0)
                    self.assertSetEqual(rows(rebuilt), expected)
                    if sign < 0:
                        self.assertLess(float(np.linalg.det(moved.cell.array)), 0)
                        self.assertGreater(baseline[2].abs().max().item(), INVARIANCE_ATOL[2])
                    assert_efs(evaluate(model, moved, rebuilt), baseline)

    def test_coincident(self):
        """Check finite E/F/σ in general multi-species environments on both model paths."""
        for seed, model, atoms, _, _ in self.cases:
            for distance in (1e-6, 0.0):
                moved = atoms.copy()
                moved.positions[1] = moved.positions[0] + [distance, 0, 0]
                with self.case(seed, moved, separation=distance):
                    graph = build_neighbor_graph(moved, RC, skin=0)
                    self.assertIn((0, 1, 0, 0, 0), rows(graph))
                    for dense in (False, True):
                        for value in evaluate(model, moved, graph, dense=dense):
                            self.assertTrue(torch.isfinite(value).all(), f"dense={dense}")

    def test_coincident_force_scale(self):
        """Isolate one dipole Gram element in a collinear three-atom environment."""
        seed = 15205
        model = small_model(seed)
        atoms = structure(seed, count=3)
        atoms.set_cell(np.eye(3) * 12)
        atoms.set_atomic_numbers([3, 8, 1])
        atoms.positions[:] = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            # Only the Li centre contributes. Its two edge coefficients are 1/2.
            model.angular_coeff.weight.fill_(-1000)
            model.angular_coeff.weight[3].zero_()
            linear, _, out = model.angular_readout
            linear.weight[0, 0], linear.weight[1, 0] = 1, -1
            out.weight[0, 0], out.weight[0, 1] = 1, -1

        def weight(d):
            return 0.25 * math.exp(-0.5*(d-1)**2) * (1 + math.cos(math.pi*d/RC))

        floor = 1e-8
        background = weight(1)
        for dense in (False, True):
            energies = {}
            for x in (0., -1e-3, 1e-3, -1e-6, 1e-6, -1e-12, 1e-12):
                atoms.positions[1, 0] = x
                with self.case(seed, atoms, dense=dense, x=x):
                    energy, force, stress = evaluate(model, atoms, dense=dense)
                    energies[x] = energy.item()
                    moment = background + weight(abs(x)) * x/max(abs(x), floor)
                    self.assertAlmostEqual(energy.item(), moment**2, delta=INVARIANCE_ATOL[0])
                    magnitude = torch.linalg.vector_norm(force[1]).item()
                    self.assertTrue(torch.isfinite(stress).all())
                    print(f"s15 coincidence dense={dense} x={x:g} Å E={energy.item():.12g} eV "
                          f"|F1|={magnitude:.12g} eV/Å")
                    if abs(x) >= floor:
                        self.assertLess(magnitude, 2.0)
                    elif x == 0:
                        predicted = 2 * background * weight(0) / floor
                        self.assertAlmostEqual(magnitude, predicted, delta=1e-10*predicted)
                    if x == 1e-6:
                        self.assertGreater(energies[x] - energies[-x], 0.4)
                    if x == 1e-12:
                        self.assertLess(max(abs(energies[t] - energies[0]) for t in (x, -x)), 3e-5)
