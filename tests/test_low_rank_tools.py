import unittest
import numpy as np
from src.low_rank_tools import truncated_svd, select_rank, analyze_ranks


class LowRankSpectralTests(unittest.TestCase):
    def test_truncated_svd_residual_matches_spectral_tail(self):
        rng = np.random.default_rng(21)
        a = rng.normal(size=(24, 7))
        _, _, report = truncated_svd(a, 3)
        self.assertAlmostEqual(report.frobenius_residual, report.spectral_tail, places=10)

    def test_low_rank_parameter_count(self):
        _, _, report = truncated_svd(np.ones((20, 8)), 2)
        self.assertEqual(report.full_parameters, 160)
        self.assertEqual(report.low_rank_parameters, 56)
        self.assertLess(report.low_rank_parameters, report.full_parameters)

    def test_rank_selection_respects_tolerance(self):
        rng = np.random.default_rng(4)
        u, _ = np.linalg.qr(rng.normal(size=(30, 5)))
        v, _ = np.linalg.qr(rng.normal(size=(12, 5)))
        singular = np.array([10.0, 2.0, 0.4, 0.05, 0.005])
        a = u @ np.diag(singular) @ v.T
        rank = select_rank(a, 0.05)
        _, _, report = truncated_svd(a, rank)
        self.assertLessEqual(report.relative_error, 0.05 + 1e-10)

    def test_tail_decreases_with_rank(self):
        rng = np.random.default_rng(12)
        a = rng.normal(size=(15, 9))
        reports = analyze_ranks(a, range(0, 7))
        tails = [r.spectral_tail for r in reports]
        self.assertTrue(all(tails[i+1] <= tails[i] + 1e-12 for i in range(len(tails)-1)))

    def test_invalid_rank_rejected(self):
        with self.assertRaises(ValueError):
            truncated_svd(np.eye(3), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
