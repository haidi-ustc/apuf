"""Stage s24 I1: validation seed sd and the 2×sd kill margin (pure standard library)."""
import statistics
import unittest

from tools.seed_sd import seed_sd


def report(e, f, s, sha, split="valid"):
    return {"command": "eval-ckpt", "model": {"ckpt": f"{sha}.pt", "sha256": sha},
            "groups": {split: {"metrics": [{"energy_mae_eV_atom": e, "force_mae_eV_A": f,
                                            "stress_mae_eV_A3": s}]}}}


class SeedSdTests(unittest.TestCase):
    RUNS = [report(0.010, 0.020, 0.0010, "a"), report(0.012, 0.021, 0.0012, "b"),
            report(0.011, 0.019, 0.0011, "c")]

    def test_margin_is_two_sample_sd_from_validation(self):
        out = seed_sd(self.RUNS)
        self.assertEqual(out["split"], "valid")
        sd = statistics.stdev([0.020, 0.021, 0.019])
        self.assertAlmostEqual(out["metrics"]["force"]["sd"], sd, places=15)
        self.assertAlmostEqual(out["metrics"]["force"]["margin"], 2 * sd, places=15)

    def test_normalised_margin_in_percentage_points(self):
        denom = {"splits": {"valid": {"energy": 0.2, "force": 0.15, "stress": 0.01}}}
        out = seed_sd(self.RUNS, denominators=denom)
        pct = [100 * v / 0.15 for v in (0.020, 0.021, 0.019)]
        self.assertAlmostEqual(out["metrics"]["force"]["normalised_percent"]["margin_pp"],
                               2 * statistics.stdev(pct), places=12)

    def test_refuses_test_split_duplicates_and_single_run(self):
        with self.assertRaises(ValueError):
            seed_sd(self.RUNS, split="test")
        with self.assertRaises(ValueError):
            seed_sd([self.RUNS[0], self.RUNS[0]])
        with self.assertRaises(ValueError):
            seed_sd(self.RUNS[:1])
        with self.assertRaises(ValueError):
            seed_sd([report(1, 1, 1, "x", split="train"), report(1, 1, 1, "y", split="train")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
