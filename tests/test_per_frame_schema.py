"""Stage s24 I1: signed stress export columns and frame identity (pure standard library)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from tools import per_frame_schema as schema


class SignedStressTests(unittest.TestCase):
    R = [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.5]]
    L = [[0.5, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, 2.5]]

    def test_signed_columns_keep_sign_and_decompose(self):
        """Catches: an export that takes abs() and loses the tensor.
        Carrying assertion: nine signed entries, sym/hydrostatic/deviatoric reconstruct R."""
        c = schema.signed_stress_columns(self.R, self.L)
        self.assertEqual(set(c), set(schema.SIGNED_STRESS_COLUMNS))
        self.assertEqual(c["stress_res_yx_eV_A3"], -4.0)
        self.assertEqual(c["stress_res_zy_eV_A3"], -8.0)
        p = (1.0 + 5.0 + 9.5) / 3
        self.assertAlmostEqual(c["stress_res_hydrostatic_eV_A3"], p, places=14)
        self.assertAlmostEqual(c["stress_res_voigt_xy_eV_A3"], (2.0 - 4.0) / 2, places=14)
        self.assertAlmostEqual(c["stress_res_voigt_yz_eV_A3"], (6.0 - 8.0) / 2, places=14)
        for axis in ("xx", "yy", "zz"):
            self.assertAlmostEqual(c[f"stress_res_dev_{axis}_eV_A3"] + p, c[f"stress_res_voigt_{axis}_eV_A3"],
                                   places=14)
        self.assertAlmostEqual(sum(c[f"stress_res_dev_{a}_eV_A3"] for a in ("xx", "yy", "zz")), 0.0, places=13)
        dev = [c[f"stress_res_dev_{a}_eV_A3"] for a in ("xx", "yy", "zz")]
        shear = [c[f"stress_res_dev_{a}_eV_A3"] for a in ("yz", "xz", "xy")]
        self.assertAlmostEqual(c["stress_res_dev_norm_eV_A3"],
                               math.sqrt(sum(x * x for x in dev) + 2 * sum(x * x for x in shear)), places=13)
        self.assertAlmostEqual(c["label_stress_hydrostatic_eV_A3"], 0.5, places=15)
        # The magnitude metric is recoverable from the signed entries.
        self.assertAlmostEqual(sum(abs(c[f"stress_res_{k}_eV_A3"]) for k in schema.NINE) / 9,
                               sum(abs(x) for row in self.R for x in row) / 9, places=14)

    def test_missing_stress_is_blank(self):
        self.assertTrue(all(v == "" for v in schema.signed_stress_columns(None, None).values()))

    def test_frame_identity_from_manifest_and_card(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "manifest.json").write_text(json.dumps(
                {"split_field": "group_id_merged", "assignment": {"valid": [4, 7, 9]}}))
            card = d / "card.json"
            card.write_text(json.dumps({"grouping": {"group_id_merged": list(range(100, 110))}}))
            self.assertEqual(schema.frame_identity(d, "valid", 3), [(4, ""), (7, ""), (9, "")])
            self.assertEqual(schema.frame_identity(d, "valid", 3, card), [(4, 104), (7, 107), (9, 109)])
            with self.assertRaises(ValueError):
                schema.frame_identity(d, "valid", 2)
            self.assertEqual(schema.frame_identity(d / "missing", "valid", 2), [("", "")] * 2)

    def test_identity_density(self):
        row = schema.identity_columns("apuf", 3, 9, 16, 320.0)
        self.assertEqual(row["density_atoms_A3"], 0.05)
        self.assertAlmostEqual(schema.det3([[2, 0, 0], [0, 3, 0], [1, 0, 4]]), 24.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
