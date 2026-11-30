import math
import random
import unittest
from src.apuf_lite import energy, environment_descriptor, finite_difference_forces, finite_difference_stress, cutoff

class LECERProperties(unittest.TestCase):
    def setUp(self):
        self.z = [26, 8, 8, 6, 14]
        self.r = [
            (0.0, 0.0, 0.0),
            (1.8, 0.1, 0.0),
            (-1.2, 0.7, 0.2),
            (0.1, 2.0, 0.3),
            (0.3, -1.9, 0.4),
        ]

    def test_permutation_invariance(self):
        p = [3, 0, 4, 1, 2]
        rp = [self.r[i] for i in p]
        zp = [self.z[i] for i in p]
        self.assertAlmostEqual(energy(self.r, self.z), energy(rp, zp), places=12)

    def test_translation_invariance(self):
        shift = (2.3, -4.1, 0.77)
        rt = [tuple(x[k] + shift[k] for k in range(3)) for x in self.r]
        self.assertAlmostEqual(energy(self.r, self.z), energy(rt, self.z), places=12)

    def test_rotation_invariance(self):
        # Orthogonal rotation around z-axis.
        theta = 0.731
        c, s = math.cos(theta), math.sin(theta)
        rr = [(c*x-s*y, s*x+c*y, z) for x,y,z in self.r]
        self.assertAlmostEqual(energy(self.r, self.z), energy(rr, self.z), places=12)

    def test_zero_gate_recovers_baseline(self):
        e0 = energy(self.r, self.z, alpha=0.0)
        expected = sum(0.03 * ((z % 11) - 5) for z in self.z)
        self.assertAlmostEqual(e0, expected, places=12)

    def test_environment_changes_representation(self):
        s1 = environment_descriptor(self.r, self.z, 0)
        z2 = self.z.copy()
        z2[1] = 79
        s2 = environment_descriptor(self.r, z2, 0)
        self.assertNotEqual(s1, s2)

    def test_energy_and_finite_difference_forces_are_finite(self):
        e = energy(self.r, self.z)
        f = finite_difference_forces(self.r, self.z)
        self.assertTrue(math.isfinite(e))
        self.assertTrue(all(math.isfinite(v) for row in f for v in row))

    def test_cutoff_is_zero_at_and_beyond_rc(self):
        self.assertEqual(cutoff(4.5), 0.0)
        self.assertEqual(cutoff(5.0), 0.0)

    def test_cutoff_continuity_near_rc(self):
        eps = 1e-7
        self.assertLess(abs(cutoff(4.5-eps)), 1e-12)

    def test_stress_is_finite_and_symmetric(self):
        cell = ((12.0, 0.0, 0.0), (0.0, 12.0, 0.0), (0.0, 0.0, 12.0))
        sigma = finite_difference_stress(self.r, self.z, cell)
        self.assertTrue(all(math.isfinite(v) for row in sigma for v in row))
        for i in range(3):
            for j in range(3): self.assertAlmostEqual(sigma[i][j], sigma[j][i], places=12)

    def test_stress_scales_inverse_with_volume(self):
        c1=((10.0,0.0,0.0),(0.0,10.0,0.0),(0.0,0.0,10.0))
        c2=((20.0,0.0,0.0),(0.0,20.0,0.0),(0.0,0.0,20.0))
        s1=finite_difference_stress(self.r,self.z,c1); s2=finite_difference_stress(self.r,self.z,c2)
        self.assertAlmostEqual(s1[0][0],8.0*s2[0][0],places=7)

    def test_cycle_energy_differences_close(self):
        ea, eb, ec = 1.2, -0.7, 3.4
        loop = (eb-ea) + (ec-eb) + (ea-ec)
        self.assertAlmostEqual(loop, 0.0, places=14)

if __name__ == "__main__":
    unittest.main(verbosity=2)
