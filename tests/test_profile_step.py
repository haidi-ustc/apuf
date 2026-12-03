"""Stage s24 I2: ordered frame ids, units and the paired ratio (pure); sampler parity (torch)."""
import json
import tempfile
import unittest
from pathlib import Path

from tools import profile_step
from tools.provenance import REQUIRED_KEYS, run_provenance

ROOT = Path(__file__).resolve().parents[1]
LI = ROOT / "examples" / "Li.xyz"


class OrderTests(unittest.TestCase):
    def test_natoms_parser_and_order_units(self):
        counts = profile_step.extxyz_natoms(LI)
        self.assertEqual(len(counts), 63)
        order = profile_step.make_order(LI, updates=12, batch=8, seed=42, structures_per_epoch=20)
        # 20 structures per epoch with batch 8 -> 8, 8, 4 per epoch: the last batch is partial.
        self.assertEqual([len(b) for b in order["updates"][:4]], [8, 8, 4, 8])
        self.assertEqual(order["frames_total"], sum(len(b) for b in order["updates"]))
        self.assertEqual(order["atoms_total"], sum(counts[i] for b in order["updates"] for i in b))
        self.assertEqual(sum(order["frame_size_histogram"].values()), order["frames_total"])
        again = profile_step.make_order(LI, updates=12, batch=8, seed=42, structures_per_epoch=20)
        self.assertEqual(profile_step.order_digest(order), profile_step.order_digest(again))

    def test_sampler_copy_matches_trainer(self):
        try:
            import train_apuf
        except ImportError:
            self.skipTest("train_apuf needs numpy/torch")
        for seed in (0, 42):
            a, b = train_apuf.CoverageShuffle(63, seed), profile_step._CoverageShuffle(63, seed)
            for count in (20, 20, 20, 20, 63):
                self.assertEqual(a.take(count), b.take(count))


class RatioTests(unittest.TestCase):
    def report(self, sha, values, key):
        return {"order_sha256": sha, "throughput": {key: {"repeats": [
            {"structures_per_second": v, "atoms_per_second": 20 * v} for v in values]}}}

    def test_paired_ratio_and_criterion(self):
        out = profile_step.paired_ratio(self.report("o", [40.0, 42.0, 44.0], "hostside"),
                                        self.report("o", [43.3, 43.3, 43.3], "native"))
        self.assertEqual(out["pairs"], 3)
        self.assertAlmostEqual(out["ratio"]["mean"], 126.0 / 3 / 43.3, places=12)
        self.assertFalse(out["meets_efficiency_criterion"])
        fast = profile_step.paired_ratio(self.report("o", [90.0, 91.0, 92.0], "sync"),
                                         self.report("o", [43.0, 43.5, 44.0], "native"))
        self.assertTrue(fast["meets_efficiency_criterion"])
        with self.assertRaises(ValueError):
            profile_step.paired_ratio(self.report("o", [1.0], "sync"), self.report("x", [1.0], "native"))

    def test_t_interval(self):
        ci = profile_step.t_interval([1.0, 2.0, 3.0])["ci95"]
        self.assertAlmostEqual(ci[0], 2.0 - 4.303 * 1.0 / 3 ** 0.5, places=12)


class ProvenanceTests(unittest.TestCase):
    def test_required_keys_present_without_torch_or_gpu(self):
        p = run_provenance(device="cpu", argv=["x", "--flag"])
        self.assertTrue(set(REQUIRED_KEYS) <= set(p))
        self.assertEqual(p["argv"], ["x", "--flag"])
        self.assertEqual(p["device_name"], "cpu")
        self.assertEqual(len(p["git"]["commit"]), 40)

    def test_order_cli_writes_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "order.json"
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                profile_step.main(["order", "--train", str(LI), "--updates", "3", "--out", str(out)])
            data = json.loads(out.read_text())
            self.assertTrue(set(REQUIRED_KEYS) <= set(data["provenance"]))
            self.assertEqual(data["order_sha256"], profile_step.order_digest(data))


if __name__ == "__main__":
    unittest.main(verbosity=2)
