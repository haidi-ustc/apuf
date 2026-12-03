"""Stage v0.7.3 I2: per-epoch clip statistics are logged and purely observational."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_apuf

CLIP_FIELDS = ("grad_clip_fraction", "grad_norm_pre_clip_p50", "grad_norm_pre_clip_p90",
               "grad_norm_pre_clip_p99", "grad_norm_pre_clip_max", "clip_multiplier_p50",
               "clip_multiplier_p90", "clip_multiplier_p99", "clip_multiplier_min")


class ClipStatisticsUnit(unittest.TestCase):
    def test_fraction_and_multiplier_match_clip_grad_norm(self):
        """Catches: a multiplier that differs from what clip_grad_norm_ applies."""
        norms = [0.5, 2.0, 4.0, 1.0]
        stats = train_apuf.clip_statistics(norms, 1.0)
        applied = []
        for norm in norms:
            p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
            p.grad = torch.tensor([norm], dtype=torch.float64)
            returned = torch.nn.utils.clip_grad_norm_([p], 1.0)
            self.assertAlmostEqual(float(returned), norm)
            applied.append(float(p.grad[0]) / norm)
        np.testing.assert_allclose(stats["clip_multiplier_min"], min(applied), rtol=1e-12)
        np.testing.assert_allclose(stats["clip_multiplier_p50"], np.percentile(applied, 50), rtol=1e-12)
        # 2.0 and 4.0 are clipped; 1.0 is scaled by 1/(1+1e-6) < 1, as torch does.
        self.assertEqual(stats["grad_clip_fraction"], 0.75)
        self.assertEqual(stats["grad_norm_pre_clip_max"], 4.0)
        self.assertEqual(stats["grad_norm_updates"], 4)

    def test_disabled_clip_reports_no_fraction(self):
        stats = train_apuf.clip_statistics([3.0, 5.0], 0.0)
        self.assertIsNone(stats["grad_clip_fraction"])
        self.assertEqual(stats["clip_multiplier_min"], 1.0)


class ClipStatisticsAreObservational(unittest.TestCase):
    def run_trainer(self, directory, clip_stats):
        sample = Path(train_apuf.__file__).parent / "examples/Li.xyz"
        split = Path(directory) / "eight.extxyz"
        lines = sample.read_text().splitlines(keepends=True)
        n = int(lines[0])
        split.write_text("".join(lines[:8 * (n + 2)]))
        out = Path(directory) / clip_stats / "model.pt"
        argv = ["train_apuf.py", "--train", str(split), "--valid", str(split),
                "--out", str(out), "--epochs", "3", "--device", "cpu", "--seed", "11",
                "--hidden", "8", "--rank", "2", "--radial-channels", "2",
                "--batch-size", "4", "--max-steps-per-epoch", "8", "--num-threads", "1",
                # A tiny clip makes every update clipped, so the path under test is active.
                "--grad-clip", "0.01", "--clip-stats", clip_stats]
        threads = torch.get_num_threads()
        try:
            with patch.object(sys, "argv", argv), patch("sys.stdout"):
                train_apuf.main()
        finally:
            torch.set_num_threads(threads)      # --num-threads is process-wide
        rows = [json.loads(line) for line in
                Path(str(out) + ".training.jsonl").read_text().splitlines()]
        return rows, torch.load(out, map_location="cpu", weights_only=False)

    def test_loss_trajectory_bit_identical_with_and_without_logging(self):
        """Catches: logging that perturbs training, or logging that is silently absent."""
        with tempfile.TemporaryDirectory() as directory:
            on_rows, on_ckpt = self.run_trainer(directory, "on")
            off_rows, off_ckpt = self.run_trainer(directory, "off")
        self.assertEqual(len(on_rows), len(off_rows))
        for on, off in zip(on_rows, off_rows):
            for key in ("train_loss", "train_energy_loss", "train_force_loss", "train_stress_loss",
                        "mean_gradient_norm", "validation_score", "learning_rate",
                        "valid_force_mae_eV_A"):
                self.assertEqual(on[key], off[key], key)  # exact float equality
            for key in CLIP_FIELDS:
                self.assertIn(key, on)        # carries the capability
                self.assertNotIn(key, off)
            self.assertEqual(on["grad_clip_fraction"], 1.0)
            self.assertLess(on["clip_multiplier_p99"], 1.0)
            self.assertEqual(on["grad_norm_updates"], on["optimizer_updates"])
        self.assertEqual(on_ckpt["best_epoch"], off_ckpt["best_epoch"])
        for key, tensor in on_ckpt["state_dict"].items():
            self.assertTrue(torch.equal(tensor, off_ckpt["state_dict"][key]), key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
