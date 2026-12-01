"""Machine-checkable stress convention (see docs/FORCE_STRESS_TRAINING.md).

Convention: row-vector geometry, r' = r (I+eps)^T and H' = H (I+eps)^T,
sigma = (1/V) dE/d eps_sym in eV/A^3, tensile positive (ASE get_stress()).
Hence tr(sigma)/3 = dE/dV, and a compressed repulsive system has sigma < 0.

The label check runs without torch; the model checks need torch.
"""
import math
import unittest
from pathlib import Path

from src.data_pipeline import parse_extxyz
from src.stress_convention import classify, label_gate, stress_volume_consistency

try:
    import torch
    from torch import nn
    from src.apuf_invariant import APUFInvariant, energy_force_stress
    HAVE_TORCH = True
except ImportError:  # label checks still run in torch-free environments
    HAVE_TORCH = False

LI_SAMPLE = Path(__file__).resolve().parents[1]/"examples"/"Li.xyz"


class LabelConventionTests(unittest.TestCase):
    def test_li_labels_are_tensile_positive_eV_per_A3(self):
        report = stress_volume_consistency(parse_extxyz(LI_SAMPLE))
        self.assertEqual(report["frames_used"], 63)
        # tr(sigma_label)/3 must equal +dE/dV (measured ~1.06, r ~0.98).
        self.assertGreater(report["correlation"], 0.9)
        self.assertGreater(report["slope_trace_over_dEdV"], 0.75)
        self.assertLess(report["slope_trace_over_dEdV"], 1.35)
        self.assertEqual(classify(report["slope_trace_over_dEdV"]),
                         "apuf_ase_tensile_positive_eV_A3")
        # Smaller cells are compressed: hydrostatic label stress grows with V.
        self.assertGreater(report["volume_trace_correlation"], 0.9)

    def test_classify_names_common_alternatives(self):
        self.assertEqual(classify(-1.0), "compressive_positive_eV_A3")
        self.assertEqual(classify(160.0), "tensile_positive_GPa")
        self.assertEqual(classify(-1600.0), "compressive_positive_kBar")
        self.assertEqual(classify(20.0), "unrecognized")

    def test_label_gate_uses_absolute_correlation_and_recognized_slopes(self):
        """S0 veto (s10 gate amendment 2). Catches: a signed correlation
        test (a clean sign reversal has correlation -1 and must STOP), and
        stopping on an unrecognized slope (must be INCONCLUSIVE)."""
        def report(slope, corr):
            return {"slope_trace_over_dEdV": slope, "correlation": corr}
        self.assertEqual(label_gate(report(1.06, 0.98)), "PASS")
        self.assertEqual(label_gate(report(-1.0, -1.0)), "STOP")
        self.assertEqual(label_gate(report(160.0, 0.95)), "STOP")
        self.assertEqual(label_gate(report(20.0, 0.99)), "INCONCLUSIVE")
        self.assertEqual(label_gate(report(-1.0, -0.5)), "INCONCLUSIVE")
        self.assertEqual(label_gate(report(1.0, 0.5)), "INCONCLUSIVE")
        self.assertEqual(label_gate(report(1.0, float("nan"))), "INCONCLUSIVE")

    def test_li_labels_pass_the_label_gate(self):
        report = stress_volume_consistency(parse_extxyz(LI_SAMPLE))
        self.assertEqual(label_gate(report), "PASS")


if HAVE_TORCH:
    class _VolumeSpring(nn.Module):
        """E = k (V - V0)^2 / (2 V0); analytic sigma = k (V - V0)/V0 * I."""
        def __init__(self, v0, k):
            super().__init__()
            self.v0 = v0; self.k = k
            self.dummy = nn.Parameter(torch.zeros((), dtype=torch.float64))

        def forward(self, atomic_numbers, positions, cell, strain=None, pbc=None, image_shifts=None):
            lat = cell if strain is None else cell @ (torch.eye(3, dtype=cell.dtype) + strain).T
            v = torch.linalg.det(lat).abs()
            return self.k*(v - self.v0)**2/(2.0*self.v0) + 0.0*positions.sum() + self.dummy


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ModelConventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = APUFInvariant(max_z=118, hidden=24, rank=4, radial_channels=3,
                                   cutoff=3.8, image_range=1).double()
        self.z = torch.tensor([3, 3, 3, 3], dtype=torch.long)
        self.pos = torch.tensor([[0.1, 0.2, 0.3], [1.6, 0.3, 0.4],
                                 [0.4, 1.7, 0.5], [2.0, 2.0, 1.1]], dtype=torch.float64)
        # Non-orthogonal cell, like the Li frames, so shear terms are non-trivial.
        self.cell = torch.tensor([[6.0, 0.0, 0.0], [-0.3, 5.9, 0.0], [0.2, 0.1, 6.1]],
                                 dtype=torch.float64)
        self.shifts = torch.tensor([[i, j, k] for i in range(-1, 2) for j in range(-1, 2)
                                    for k in range(-1, 2)], dtype=torch.float64)
        self.volume = float(torch.linalg.det(self.cell).abs())

    def _energy(self, pos, cell):
        return float(self.model(self.z, pos, cell, pbc=(True, True, True), image_shifts=self.shifts))

    def test_trace_over_three_equals_volume_derivative(self):
        _, _, s = energy_force_stress(self.model, self.z, self.pos, self.cell, create_graph=False,
                                      pbc=(True, True, True), image_shifts=self.shifts)
        d = 1e-5
        ep = self._energy(self.pos*(1+d), self.cell*(1+d))
        em = self._energy(self.pos*(1-d), self.cell*(1-d))
        dedv = (ep - em)/(self.volume*((1+d)**3 - (1-d)**3))
        self.assertAlmostEqual(float(torch.trace(s))/3.0, dedv, places=7)

    def test_shear_component_matches_symmetric_strain(self):
        _, _, s = energy_force_stress(self.model, self.z, self.pos, self.cell, create_graph=False,
                                      pbc=(True, True, True), image_shifts=self.shifts)
        h = 1e-5
        for a, b in ((0, 1), (0, 2), (1, 2)):
            ep = torch.zeros((3, 3), dtype=torch.float64); ep[a, b] = ep[b, a] = 0.5*h
            fd = (float(self.model(self.z, self.pos, self.cell, strain=ep, image_shifts=self.shifts))
                  - float(self.model(self.z, self.pos, self.cell, strain=-ep, image_shifts=self.shifts)))
            fd /= 2.0*h*self.volume
            self.assertAlmostEqual(float(s[a, b]), fd, places=7)
            self.assertAlmostEqual(float(s[b, a]), fd, places=7)

    def test_compressed_volume_spring_has_negative_stress(self):
        v = self.volume
        for v0, sign in ((1.2*v, -1.0), (0.8*v, 1.0)):
            spring = _VolumeSpring(v0=v0, k=0.5)
            _, _, s = energy_force_stress(spring, self.z, self.pos, self.cell, create_graph=False,
                                          pbc=(True, True, True))
            expected = 0.5*(v - v0)/v0
            self.assertTrue(torch.allclose(s, expected*torch.eye(3, dtype=torch.float64), atol=1e-10))
            self.assertEqual(math.copysign(1.0, float(torch.trace(s))), sign)


if __name__ == "__main__":
    unittest.main(verbosity=2)
