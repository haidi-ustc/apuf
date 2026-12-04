"""Stage s24 V2: stress error decomposition against a hand-computed fixture (pure standard library)."""
import math
import unittest

from tools.stress_components import frame_terms, pearson, stress_component_report

# Hand-computed fixture (residual = prediction - label, eV/Å^3):
#   R1 = [[1,2,0],[0,1,0],[0,0,1]]  |R|^2=7  diag 3  off 4  p=1 -> hyd 3  dev 2  skew 2
#   R2 = 0                           all zero
#   R3 = diag(-2,1,1)                |R|^2=6  diag 6  off 0  p=0 -> hyd 0  dev 6  skew 0
# Totals: 13 = hyd 3 + dev 8 + skew 2 = diag 9 + off 4.
R = [[[1, 2, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[-2, 0, 0], [0, 1, 0], [0, 0, 1]]]
LABELS = [[[3, 0, 0], [0, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 2, 0], [0, 0, 0]]]


class DecompositionTests(unittest.TestCase):
    def test_frame_terms(self):
        t = frame_terms(R[0])
        self.assertEqual((t["total"], t["diagonal"], t["offdiagonal"]), (7.0, 3.0, 4.0))
        self.assertAlmostEqual(t["hydrostatic"], 3.0, places=14)
        self.assertAlmostEqual(t["deviatoric"], 2.0, places=14)
        self.assertAlmostEqual(t["antisymmetric"], 2.0, places=14)

    def test_report_matches_hand_computation(self):
        """Carrying assertion: every number of the report equals the hand-computed fixture."""
        r = stress_component_report(R, LABELS, volumes=[100.0, 50.0, 25.0], natoms=[10, 10, 10])
        self.assertEqual(r["frames"], 3)
        self.assertAlmostEqual(r["rms_eV_A3"]["all"], math.sqrt(13 / 27), places=14)
        self.assertAlmostEqual(r["rms_eV_A3"]["diagonal"], 1.0, places=14)
        self.assertAlmostEqual(r["rms_eV_A3"]["offdiagonal"], math.sqrt(4 / 18), places=14)
        self.assertAlmostEqual(r["diagonal_over_offdiagonal_rms"], 1.0 / math.sqrt(4 / 18), places=12)
        sq = r["squared_share"]
        for key, value in (("hydrostatic", 3 / 13), ("deviatoric", 8 / 13), ("antisymmetric", 2 / 13),
                           ("diagonal", 9 / 13), ("offdiagonal", 4 / 13)):
            self.assertAlmostEqual(sq[key], value, places=14, msg=key)
        self.assertAlmostEqual(sq["hydrostatic"] + sq["deviatoric"] + sq["antisymmetric"], 1.0, places=14)
        self.assertEqual(r["concentration"]["top_1pct"], {"frames": 1, "share": 7 / 13})
        self.assertEqual(r["concentration"]["top_5pct"]["frames"], 1)
        self.assertEqual(r["top_frames_by_squared_error"], [0])
        self.assertAlmostEqual(r["mean_pressure_residual_eV_A3"], 1 / 3, places=14)
        rms = [math.sqrt(7 / 9), 0.0, math.sqrt(6 / 9)]
        self.assertAlmostEqual(r["corr_frame_rms_vs_label_norm"], pearson(rms, [3.0, 1.0, 2.0]), places=14)
        self.assertAlmostEqual(r["corr_frame_rms_vs_number_density"], pearson(rms, [0.1, 0.2, 0.4]), places=14)
        self.assertAlmostEqual(r["rms_GPa"]["diagonal"], 160.21766208, places=8)

    def test_pearson_by_hand(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0, places=14)
        self.assertAlmostEqual(pearson([1, 2, 3], [3, 2, 1]), -1.0, places=14)
        self.assertIsNone(pearson([1, 1, 1], [1, 2, 3]))

    def test_concentration_counts(self):
        """k = ceil(q n): 200 frames -> 2 and 10; one dominant frame owns its share."""
        frames = [[[0.01, 0, 0], [0, 0, 0], [0, 0, 0]]] * 199 + [[[1.0, 0, 0], [0, 0, 0], [0, 0, 0]]]
        r = stress_component_report(frames)
        self.assertEqual(r["concentration"]["top_1pct"]["frames"], 2)
        self.assertEqual(r["concentration"]["top_5pct"]["frames"], 10)
        total = 199 * 1e-4 + 1.0
        self.assertAlmostEqual(r["concentration"]["top_1pct"]["share"], (1.0 + 1e-4) / total, places=12)
        self.assertEqual(r["top_frames_by_squared_error"][0], 199)
        self.assertNotIn("corr_frame_rms_vs_label_norm", r)

    def test_empty(self):
        self.assertIsNone(stress_component_report([]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
