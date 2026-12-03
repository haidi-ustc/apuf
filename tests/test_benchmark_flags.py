"""Stage v0.7.3 I5: the APUF benchmark times the configuration it is asked to time."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.apuf_invariant import APUFInvariant

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_apuf_invariant.py"
spec = importlib.util.spec_from_file_location("benchmark_apuf_invariant", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def count(**config):
    return sum(p.numel() for p in APUFInvariant(**config).parameters())


class BenchmarkFlagTests(unittest.TestCase):
    def run_bench(self, *argv):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            with patch("sys.stdout"):
                bench.main(["--device", "cpu", "--atoms", "4", "--steps", "1", "--warmup", "0",
                            "--json-out", str(out), *argv])
            return json.loads(out.read_text())

    def test_defaults_are_the_historical_benchmark_model(self):
        a = bench.build_parser().parse_args([])
        self.assertEqual((a.hidden, a.rank, a.radial_channels, a.cutoff, a.max_z, a.element),
                         (32, 4, 3, 4.5, 118, None))
        report = self.run_bench("--no-phases")
        self.assertEqual(report["parameters"], count(hidden=32, rank=4, radial_channels=3, cutoff=4.5))

    def test_size_flags_reach_the_timed_model(self):
        """Catches: flags that are parsed but not used to build the model.
        Carrying assertion: the reported parameter count equals the requested configuration's."""
        report = self.run_bench("--hidden", "16", "--rank", "3", "--radial-channels", "5",
                                "--cutoff", "5.0", "--element", "3", "--backend", "sparse",
                                "--batch-size", "8", "--stress-per-batch", "8")
        self.assertEqual(report["parameters"], count(hidden=16, rank=3, radial_channels=5, cutoff=5.0))
        self.assertEqual((report["config"]["hidden"], report["config"]["radial_channels"],
                          report["config"]["cutoff"]), (16, 5, 5.0))
        sparse = report["phases"]["sparse"]
        for phase in ("energy_only", "ef_infer", "efs_infer", "ef_train", "efs_train", "optimizer"):
            self.assertGreater(sparse["ms_per_call"][phase], 0.0)
        cost = sparse["cost_model"]
        self.assertEqual((cost["batch_size"], cost["stress_per_batch"]), (8, 8))
        self.assertAlmostEqual(cost["ms_per_optimizer_update"],
                               8 * sparse["ms_per_call"]["efs_train"] + sparse["ms_per_call"]["optimizer"])

    def test_config_from_checkpoint(self):
        config = dict(max_z=118, hidden=12, rank=3, radial_channels=4, cutoff=5.0, radial_scalars=True,
                      radial_species=True, angular_quadrupole=True, angular_species_rank=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.pt"
            torch.save({"state_dict": {}, "config": config}, path)
            report = self.run_bench("--no-phases", "--config-from-ckpt", str(path))
        self.assertEqual(report["parameters"], count(**config))
        self.assertEqual(report["config_source"], str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
