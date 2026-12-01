"""PLAN §5.3. Measure a known pair amplitude through the production model."""
import math
import unittest

import numpy as np
import torch

from contract_helpers import evaluate, geometry, rows, single_thread, small_model, structure
from src.neighbors import build_neighbor_graph


class CutoffContract(unittest.TestCase):
    rc = 4.0
    seed = 15300

    @classmethod
    def setUpClass(cls):
        single_thread(cls)
        cls.model = small_model(cls.seed, cls.rc)
        # Read only the second scalar Gaussian density through the native MLP.
        # SiLU(x) - SiLU(-x) = x. Each directed edge contributes g(r) * c(r).
        with torch.no_grad():
            for parameter in cls.model.parameters():
                parameter.zero_()
            linear, _, out = cls.model.radial_readout
            channel = cls.model.hidden + cls.model.rank + 1
            linear.weight[0, channel] = 1
            linear.weight[1, channel] = -1
            out.weight[0, :2] = torch.tensor([1., -1.], dtype=out.weight.dtype)
        cls.dimer = structure(cls.seed, count=2)
        cls.dimer.set_cell(np.eye(3) * 16)
        # Exact x separation at the tie. Only vary x in the sweep.
        cls.dimer.positions[:, 0] = [0, cls.rc]
        cls.dimer.positions[1, 1:] = cls.dimer.positions[0, 1:]
        # Keep both edges even above rc so masking is the model's responsibility.
        cls.graph = build_neighbor_graph(cls.dimer, cls.rc, skin=0.1)

    def sample(self, offset, forces=False):
        atoms = self.dimer.copy()
        atoms.positions[1, 0] += offset
        if forces:
            return evaluate(self.model, atoms, self.graph)[1]
        with torch.no_grad():
            value = self.model(torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.positions),
                               torch.as_tensor(atoms.cell.array), edge_index=self.graph[0],
                               edge_shifts=self.graph[1])
        return value.item()

    def test_value(self):
        with self.subTest(**geometry(self.seed, self.dimer, self.rc)):
            self.assertSetEqual(rows(self.graph), {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)})
            prior = math.inf
            for delta in (1e-2, 1e-3, 1e-4):
                inside = self.sample(-delta)
                self.assertGreater(inside, 0)
                self.assertLess(inside, prior)
                # Max g = 1; two directed edges and sin(x)^2 <= x^2.
                self.assertLessEqual(inside, 2 * (math.pi * delta / (2 * self.rc))**2)
                prior = inside
            for offset in (0, 1e-6, 1e-2):
                self.assertEqual(self.sample(offset), 0.0)

    def test_first_derivative(self):
        for h in (1e-3, 5e-4):
            with self.subTest(**geometry(self.seed, self.dimer, self.rc), step=h):
                left = (3*self.sample(0) - 4*self.sample(-h) + self.sample(-2*h)) / (2*h)
                right = (-3*self.sample(0) + 4*self.sample(h) - self.sample(2*h)) / (2*h)
                self.assertEqual(right, 0.0)
                self.assertLessEqual(abs(right - left), 3e-7)

    def test_force(self):
        for offset in (-1e-3, -1e-6, 0, 1e-6):
            with self.subTest(**geometry(self.seed, self.dimer, self.rc), offset=offset):
                force = self.sample(offset, forces=True)
                self.assertTrue(torch.isfinite(force).all())
                if offset < 0:
                    self.assertGreater(force[1, 0].item(), 0)
                else:
                    self.assertEqual(force.abs().max().item(), 0)

    def test_curvature_jump(self):
        """Right minus left, predicted -0.3741386043 eV/Å²; print both measured limits."""
        amplitude = 2 * math.exp(-0.5)
        expected = -math.pi**2 * amplitude / (2 * self.rc**2)
        for h in (1e-3, 5e-4):
            with self.subTest(**geometry(self.seed, self.dimer, self.rc), step=h):
                def curvature(step):
                    return (2*self.sample(0) - 5*self.sample(step) + 4*self.sample(2*step)
                            - self.sample(3*step)) / step**2

                left, right = curvature(-h), curvature(h)
                jump = right - left
                print(f"s15 cutoff h={h:g} Å left={left:.10g} right={right:.10g} "
                      f"jump={jump:.10g} predicted={expected:.10g} eV/Å²", flush=True)
                self.assertEqual(right, 0.0)
                self.assertAlmostEqual(jump, expected, delta=3e-7)
