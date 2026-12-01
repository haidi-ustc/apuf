"""PLAN §5.3. Measure a known pair amplitude through the production model."""
import math

import numpy as np
import torch

from contract_helpers import ContractCase, evaluate, rows, single_thread, small_model, structure
from src.neighbors import build_neighbor_graph


class CutoffContract(ContractCase):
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

    def setUp(self):
        self.samples = []

    def sweep(self, **details):
        return self.case(self.seed, self.dimer, self.rc, related=self.samples, **details)

    def sample(self, offset, forces=False):
        atoms = self.dimer.copy()
        atoms.positions[1, 0] += offset
        self.samples.append(atoms)
        if forces:
            return evaluate(self.model, atoms, self.graph)[1]
        with torch.no_grad():
            value = self.model(torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.positions),
                               torch.as_tensor(atoms.cell.array), edge_index=self.graph[0],
                               edge_shifts=self.graph[1])
        return value.item()

    def amplitude(self, distance):
        width = self.rc / 3
        return 2 * math.exp(-0.5 * ((distance - 2*width) / width)**2)

    def test_value(self):
        with self.sweep():
            self.assertSetEqual(rows(self.graph), {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)})
            prior = math.inf
            for delta in (1e-2, 1e-3, 1e-4):
                inside = self.sample(-delta)
                self.assertGreater(inside, 0)
                self.assertLess(inside, prior)
                # Max g = 1; two directed edges and sin(x)^2 <= x^2.
                self.assertLessEqual(inside, 2 * (math.pi * delta / (2 * self.rc))**2)
                # Complementary-angle evaluation avoids cancellation at the endpoint.
                expected = self.amplitude(self.rc - delta) * math.sin(math.pi*delta/(2*self.rc))**2
                self.assertAlmostEqual(inside, expected, delta=1e-6*expected)
                prior = inside
            for offset in (0, 1e-6, 1e-2):
                self.assertEqual(self.sample(offset), 0.0)

    def test_first_derivative(self):
        for h in (1e-3, 5e-4):
            with self.sweep(step=h):
                left = (3*self.sample(0) - 4*self.sample(-h) + self.sample(-2*h)) / (2*h)
                right = (-3*self.sample(0) + 4*self.sample(h) - self.sample(2*h)) / (2*h)
                self.assertEqual(right, 0.0)
                amplitude_prime = -3 * self.amplitude(self.rc) / self.rc
                envelope_second = math.pi**2 / (2*self.rc**2)
                bound = 1.05 * (h**2 / 3) * abs(3 * amplitude_prime * envelope_second)
                self.assertLessEqual(abs(right - left), bound)

    def test_force(self):
        for offset in (-1e-3, -1e-6, 0, 1e-6):
            with self.sweep(offset=offset):
                force = self.sample(offset, forces=True)
                self.assertTrue(torch.isfinite(force).all())
                if offset < 0:
                    self.assertGreater(force[1, 0].item(), 0)
                    curvature = math.pi**2 * self.amplitude(self.rc) / (2*self.rc**2)
                    magnitude = torch.linalg.vector_norm(force, dim=1).max().item()
                    self.assertLessEqual(magnitude, 1.1 * curvature * abs(offset))
                else:
                    self.assertEqual(force.abs().max().item(), 0)

    def test_curvature_jump(self):
        """Right minus left, predicted -0.3741386043 eV/Å²; print both measured limits."""
        jumps = []
        amplitude = self.amplitude(self.rc)
        expected = -math.pi**2 * amplitude / (2 * self.rc**2)
        for h in (1e-3, 5e-4):
            with self.sweep(step=h):
                def curvature(step):
                    return (2*self.sample(0) - 5*self.sample(step) + 4*self.sample(2*step)
                            - self.sample(3*step)) / step**2

                left, right = curvature(-h), curvature(h)
                jump = right - left
                print(f"s15 cutoff h={h:g} Å left={left:.10g} right={right:.10g} "
                      f"jump={jump:.10g} predicted={expected:.10g} eV/Å²", flush=True)
                jumps.append(jump)
                self.assertEqual(right, 0.0)
                self.assertAlmostEqual(jump, expected, delta=3e-7)
        with self.sweep():
            coarse, fine = jumps
            extrapolated = (4*fine - coarse) / 3
            print(f"s15 Richardson jump={extrapolated:.12g} eV/Å²", flush=True)
            self.assertAlmostEqual(extrapolated, expected, delta=5e-8)
