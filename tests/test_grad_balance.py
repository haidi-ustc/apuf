"""Stage v0.7.3 I1 (grad-balance) and I3.2 (eval-ckpt --per-frame-out) on the examples/Li.xyz split."""
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.apuf_invariant import APUFInvariant
from src.data_pipeline import prepare_dataset
from train_apuf import make_cache, training_sample_loss

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diagnose_v071_gb", ROOT/"tools"/"diagnose_v071.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)

CONFIG = {"max_z": 118, "hidden": 8, "rank": 2, "radial_channels": 2, "cutoff": 5.0,
          "radial_scalars": True, "radial_species": True, "angular_quadrupole": True,
          "angular_species_rank": 2}


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="apuf_gb_"))
        cls.split = cls.tmp/"split"
        prepare_dataset(ROOT/"examples"/"Li.xyz", cls.split, use_mattersim=False)
        torch.manual_seed(3)
        cls.ckpt = cls.tmp/"m.pt"
        torch.save({"state_dict": APUFInvariant(**CONFIG).state_dict(), "config": CONFIG,
                    "code_version": "test"}, cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_tool(self, *argv):
        out = self.tmp/"report.json"
        loaded = []
        real_load = diagnose._load_split

        def recording_load(split_dir, split, first=None):
            loaded.append(split)
            return real_load(split_dir, split, first)

        with patch("sys.stdout", new_callable=io.StringIO), \
                patch.object(diagnose, "_load_split", recording_load):
            code = diagnose.main(list(argv)+["--json-out", str(out)])
        return code, json.loads(out.read_text()), loaded


class GradBalanceTests(Fixture):
    def balance(self, *extra):
        return self.run_tool("grad-balance", "--ckpt", str(self.ckpt), "--split-dir", str(self.split),
                             "--batches", "2", "--batch", "3", "--device", "cpu", *extra)

    def test_total_norm_matches_the_trainer_gradient(self):
        """Catches: per-term gradients that do not add up to the gradient the trainer clips.
        Carrying assertion: norm_total_pre_clip equals an independent trainer-style backward."""
        before = hashlib.sha256(self.ckpt.read_bytes()).hexdigest()
        code, report, loaded = self.balance()
        self.assertEqual(code, 0)
        self.assertEqual(loaded, ["train"])                     # never reads valid/test
        self.assertEqual(hashlib.sha256(self.ckpt.read_bytes()).hexdigest(), before)
        self.assertEqual(report["model"]["sha256"], before)
        row = report["batches"][0]
        # Independent recomputation, exactly as train_apuf accumulates one batch.
        from src.apuf_invariant import model_from_config
        from src.data_pipeline import load_ase_atoms
        model = model_from_config(CONFIG)
        model.load_state_dict(torch.load(self.ckpt, weights_only=False)["state_dict"])
        model.train()
        atoms, _ = load_ase_atoms(str(self.split/"train.extxyz"))
        cache = make_cache([atoms[i] for i in row["frame_indices"]], torch.device("cpu"), 5.0,
                           neighbor_skin=0.5, neighbor_builder="ase")
        stress = [k for k, item in enumerate(cache) if item["stress"] is not None][:3]
        model.zero_grad(set_to_none=True)
        for k, item in enumerate(cache):
            loss, *_ = training_sample_loss(model, item, k in stress, len(cache), len(stress),
                                            1.0, 1.0, 0.1, "GPa")
            loss.backward()
        independent = torch.linalg.vector_norm(torch.stack(
            [p.grad.norm() for p in model.parameters() if p.grad is not None])).item()
        np.testing.assert_allclose(row["norm_total_pre_clip"], independent, rtol=1e-5)
        self.assertLessEqual(row["decomposition_residual_norm"], 1e-6 * row["norm_total_pre_clip"])
        self.assertGreater(row["stress_frames"], 0)
        self.assertEqual(row["clip_multiplier"], min(1.0, 1.0/(row["norm_total_pre_clip"]+1e-6)))

    def test_stress_term_is_weighted_and_implied_weight_is_invariant(self):
        """Catches: unweighted g_S, or an implied weight that ignores lambda_stress.
        Carrying assertion: doubling lambda_stress doubles norm_S and leaves the implied weight fixed."""
        _, base, _ = self.balance()
        _, doubled, _ = self.balance("--lambda-stress", "0.2")
        for a, b in zip(base["batches"], doubled["batches"]):
            np.testing.assert_allclose(b["norm_S"], 2.0 * a["norm_S"], rtol=1e-6)
            np.testing.assert_allclose(b["norm_F"], a["norm_F"], rtol=1e-12)
        s = base["summary"]
        ratios = [r["ratio_F_over_S"] for r in base["batches"]]
        np.testing.assert_allclose(s["implied_stress_weight_equal_FS_norm"], 0.1 * np.median(ratios),
                                   rtol=1e-12)
        np.testing.assert_allclose(doubled["summary"]["implied_stress_weight_equal_FS_norm"],
                                   s["implied_stress_weight_equal_FS_norm"], rtol=1e-6)
        for key in ("cos_EF", "cos_ES", "cos_FS"):
            self.assertLessEqual(abs(base["batches"][0][key]), 1.0 + 1e-12)

    def test_panel_is_reproducible_and_seeded(self):
        _, report, _ = self.balance()
        n = report["train_frames"]
        expected = diagnose.grad_balance_panel(n, 2, 3, 0)
        self.assertEqual([r["frame_indices"] for r in report["batches"]], expected)
        self.assertNotEqual(diagnose.grad_balance_panel(n, 2, 3, 1), expected)
        self.assertEqual(len({i for b in expected for i in b}), 6)   # without replacement
        with self.assertRaises(SystemExit):
            diagnose.grad_balance_panel(5, 2, 3, 0)


class PerFrameOutputTests(Fixture):
    def test_per_frame_rows_reproduce_pooled_metrics(self):
        """Catches: per-frame rows that cannot be re-aggregated to the reported metrics.
        Carrying assertion: pooled sums over the CSV equal the eval-ckpt metrics."""
        path = self.tmp/"frames.csv"
        code, report, loaded = self.run_tool("eval-ckpt", "--ckpt", str(self.ckpt), "--split-dir",
                                             str(self.split), "--split", "valid", "--skins", "0.5",
                                             "--device", "cpu", "--per-frame-out", str(path))
        self.assertEqual(code, 0)
        self.assertNotIn("test", loaded)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        group = report["groups"]["valid"]
        self.assertEqual(len(rows), group["frames"])
        self.assertEqual(report["per_frame_out"]["rows"], len(rows))
        self.assertEqual([int(r["index"]) for r in rows], list(range(len(rows))))
        metrics = group["metrics"][0]
        energy = np.mean([abs(float(r["energy_residual_eV_atom"])) for r in rows])
        force = (sum(float(r["force_mae_eV_A"]) * int(r["force_components"]) for r in rows)
                 / sum(int(r["force_components"]) for r in rows))
        labelled = [r for r in rows if int(r["stress_components"])]
        stress = (sum(float(r["stress_mae_eV_A3"]) * int(r["stress_components"]) for r in labelled)
                  / sum(int(r["stress_components"]) for r in labelled))
        np.testing.assert_allclose(energy, metrics["energy_mae_eV_atom"], rtol=1e-12)
        np.testing.assert_allclose(force, metrics["force_mae_eV_A"], rtol=1e-12)
        np.testing.assert_allclose(stress, metrics["stress_mae_eV_A3"], rtol=1e-12)
        self.assertTrue(all(int(r["stress_components"]) == 9 for r in labelled))
        self.assertEqual(report["model"]["sha256"], hashlib.sha256(self.ckpt.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)
