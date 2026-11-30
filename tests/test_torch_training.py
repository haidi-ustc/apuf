import math
import unittest
import torch

from src.torch_lecer import PeriodicLECER, energy_force_stress, joint_training_step


class TorchJointTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = PeriodicLECER(hidden=16, rank=3, cutoff=3.5, image_range=1)
        self.z = torch.tensor([14, 8, 8], dtype=torch.long)
        self.pos = torch.tensor(
            [[0.2, 0.3, 0.4], [1.8, 0.4, 0.5], [0.5, 1.9, 0.6]],
            dtype=torch.float64,
        )
        self.cell = torch.eye(3, dtype=torch.float64) * 8.0
        self.model = self.model.double()

    def test_energy_force_stress_finite(self):
        e, f, s = energy_force_stress(self.model, self.z, self.pos, self.cell)
        self.assertTrue(torch.isfinite(e))
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue(torch.isfinite(s).all())
        self.assertTrue(torch.allclose(s, s.T, atol=1e-10, rtol=1e-10))


    def test_force_matches_energy_finite_difference(self):
        e, force, stress = energy_force_stress(self.model, self.z, self.pos, self.cell)
        h = 1e-5
        plus = self.pos.clone()
        minus = self.pos.clone()
        plus[0, 0] += h
        minus[0, 0] -= h
        ep = self.model(self.z, plus, self.cell).detach()
        em = self.model(self.z, minus, self.cell).detach()
        fd_force = -(ep - em) / (2.0 * h)
        self.assertAlmostEqual(float(force[0, 0].detach()), float(fd_force), places=6)

    def test_stress_matches_strain_finite_difference(self):
        e, force, stress = energy_force_stress(self.model, self.z, self.pos, self.cell)
        h = 1e-5
        eps_p = torch.zeros((3, 3), dtype=torch.float64)
        eps_m = torch.zeros((3, 3), dtype=torch.float64)
        eps_p[0, 0] = h
        eps_m[0, 0] = -h
        ep = self.model(self.z, self.pos, self.cell, strain=eps_p).detach()
        em = self.model(self.z, self.pos, self.cell, strain=eps_m).detach()
        volume = torch.linalg.det(self.cell).abs()
        fd_stress = (ep - em) / (2.0 * h * volume)
        self.assertAlmostEqual(float(stress[0, 0].detach()), float(fd_stress), places=6)

    def test_rotation_invariance(self):
        theta = 0.63
        c, s = math.cos(theta), math.sin(theta)
        q = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        e1 = self.model(self.z, self.pos, self.cell)
        e2 = self.model(self.z, self.pos @ q.T, self.cell @ q.T)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-10, rtol=1e-10))

    def test_translation_invariance(self):
        shift = torch.tensor([2.1, -0.8, 1.4], dtype=torch.float64)
        e1 = self.model(self.z, self.pos, self.cell)
        e2 = self.model(self.z, self.pos + shift, self.cell)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-10, rtol=1e-10))

    def test_permutation_invariance(self):
        p = torch.tensor([2, 0, 1])
        e1 = self.model(self.z, self.pos, self.cell)
        e2 = self.model(self.z[p], self.pos[p], self.cell)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-10, rtol=1e-10))

    def test_joint_energy_force_stress_training_updates_parameters(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        sample = {
            "atomic_numbers": self.z,
            "positions": self.pos,
            "cell": self.cell,
            "energy": torch.tensor(0.2, dtype=torch.float64),
            "forces": torch.zeros_like(self.pos),
            "stress": torch.zeros((3, 3), dtype=torch.float64),
            "energy_mask": True,
            "force_mask": torch.ones_like(self.pos, dtype=torch.bool),
            "stress_mask": torch.ones((3, 3), dtype=torch.bool),
        }
        before = self.model.element.weight.detach().clone()
        report = joint_training_step(self.model, opt, [sample])
        after = self.model.element.weight.detach()
        self.assertTrue(math.isfinite(report["loss"]))
        self.assertFalse(torch.equal(before, after))
        self.assertGreater(report["loss_energy"], 0.0)
        self.assertGreaterEqual(report["loss_force"], 0.0)
        self.assertGreaterEqual(report["loss_stress"], 0.0)

    def test_missing_force_stress_labels_are_masked(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        sample = {
            "atomic_numbers": self.z,
            "positions": self.pos,
            "cell": self.cell,
            "energy": torch.tensor(0.0, dtype=torch.float64),
            "forces": torch.full_like(self.pos, float("nan")),
            "stress": torch.full((3, 3), float("nan"), dtype=torch.float64),
            "force_mask": torch.zeros_like(self.pos, dtype=torch.bool),
            "stress_mask": torch.zeros((3, 3), dtype=torch.bool),
        }
        report = joint_training_step(self.model, opt, [sample])
        self.assertTrue(math.isfinite(report["loss"]))
        self.assertEqual(report["loss_force"], 0.0)
        self.assertEqual(report["loss_stress"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
