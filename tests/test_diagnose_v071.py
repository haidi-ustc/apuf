"""tools/diagnose_v071.py on the 63-frame examples/Li.xyz split.

Checks that every subcommand runs, that the parity gates FAIL when the numpy
builder is wrong (so a broken builder cannot pass), and that model
evaluation never loads the test split unless --split test is given.
"""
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

import src.neighbors as neighbors
from src.apuf_invariant import APUFInvariant
from src.data_pipeline import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diagnose_v071", ROOT/"tools"/"diagnose_v071.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)

_real_numpy_arrays = neighbors.numpy_neighbor_arrays


def _drop_first_edge(*args, **kwargs):
    """Mutant builder: loses one directed edge per frame."""
    result = _real_numpy_arrays(*args, **kwargs)
    if result is None:
        return None
    i, j, s = result
    return i[1:], j[1:], s[1:]


class DiagnoseToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="apuf_diag_"))
        cls.split = cls.tmp/"split"
        prepare_dataset(ROOT/"examples"/"Li.xyz", cls.split, use_mattersim=False)
        config = {"max_z": 118, "hidden": 64, "rank": 8, "radial_channels": 4, "cutoff": 5.0,
                  "radial_scalars": True, "radial_species": True, "angular_quadrupole": True,
                  "angular_species_rank": 4}
        torch.manual_seed(0)
        cls.ckpt = cls.tmp/"m.pt"
        torch.save({"state_dict": APUFInvariant(**config).state_dict(), "config": config,
                    "code_version": "test"}, cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_tool(self, *argv):
        out = self.tmp/"report.json"
        with patch("sys.stdout", new_callable=io.StringIO):
            code = diagnose.main(list(argv)+["--json-out", str(out)])
        return code, json.loads(out.read_text())

    def test_profile_cache_covers_all_splits(self):
        code, report = self.run_tool("profile-cache", "--split-dir", str(self.split), "--cutoff", "5.0",
                                     "--skin", "0.5", "--builder", "numpy", "--device", "cpu")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(report["per_split"]), ["test", "train", "valid"])
        for st in report["per_split"].values():
            self.assertGreater(st["edges"], 0)
            self.assertEqual(st["builder_numpy"], st["frames"])
        self.assertGreater(report["cache_seconds_synchronized_all_splits"], 0.0)
        self.assertTrue(0.0 < report["graph_fraction"] <= 1.0)

    def test_graph_parity_passes_and_fails_a_wrong_builder(self):
        """Catches: a parity check that cannot fail (mutant builder must give
        FAIL, exit 1) or that passes vacuously when numpy declines every frame."""
        args = ("graph-parity", "--split-dir", str(self.split), "--cutoff", "5.0", "--skin", "0.5")
        code, report = self.run_tool(*args)
        self.assertEqual((code, report["verdict"]), (0, "PASS"))
        self.assertEqual(report["numpy_covered_frames"], report["frames"])
        self.assertEqual(report["frames"], 63)
        with patch.object(neighbors, "numpy_neighbor_arrays", _drop_first_edge):
            code, report = self.run_tool(*args)
        self.assertEqual((code, report["verdict"]), (1, "FAIL"))
        self.assertEqual(report["mismatched_frames_total"], 63)
        with patch.object(neighbors, "numpy_builder_plan", lambda *a, **k: (None, "candidate_cap")):
            code, report = self.run_tool(*args)
        self.assertEqual(code, 2)
        self.assertTrue(report["verdict"].startswith("VACUOUS"))

    def test_eval_ckpt_needs_an_explicit_split_and_never_implies_test(self):
        """Catches: an evaluation that defaults to (or silently adds) the test split."""
        with patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit):
                diagnose.main(["eval-ckpt", "--ckpt", str(self.ckpt), "--split-dir", str(self.split),
                               "--device", "cpu"])
        loaded = []
        real_load = diagnose._load_split

        def recording_load(split_dir, split, first=None):
            loaded.append(split)
            return real_load(split_dir, split, first)

        with patch.object(diagnose, "_load_split", recording_load):
            code, report = self.run_tool("eval-ckpt", "--ckpt", str(self.ckpt), "--split-dir",
                                         str(self.split), "--split", "valid", "--split", "train",
                                         "--first", "5", "--skins", "0.5", "0.5", "0.001",
                                         "--device", "cpu", "--per-frame")
        self.assertNotIn("test", loaded)
        self.assertEqual(sorted(report["groups"]), ["train_first5", "valid"])
        self.assertEqual(report["groups"]["train_first5"]["frames"], 5)
        self.assertEqual((code, report["verdict"]), (0, "PASS"))
        self.assertEqual(len(report["groups"]["valid"]["comparisons"]), 2)

    def test_eval_ckpt_fails_when_the_numpy_builder_drops_edges(self):
        """Catches: eval parity that cannot detect a builder losing an edge."""
        with patch.object(neighbors, "numpy_neighbor_arrays", _drop_first_edge):
            code, report = self.run_tool("eval-ckpt", "--ckpt", str(self.ckpt), "--split-dir",
                                         str(self.split), "--split", "valid", "--skins", "0.5",
                                         "--builders", "ase", "numpy", "--device", "cpu")
        self.assertEqual((code, report["verdict"]), (1, "FAIL"))

    def test_grad_parity_on_a_split_batch(self):
        code, report = self.run_tool("grad-parity", "--ckpt", str(self.ckpt), "--split-dir",
                                     str(self.split), "--split", "train", "--batch", "4",
                                     "--skins", "0.5", "0.001", "--builders", "ase", "numpy",
                                     "--device", "cpu")
        self.assertEqual((code, report["verdict"]), (0, "PASS"))
        self.assertEqual(report["frames"], 4)
        self.assertGreater(report["edges"][0], report["edges"][1])
        with patch.object(neighbors, "numpy_neighbor_arrays", _drop_first_edge):
            code, report = self.run_tool("grad-parity", "--ckpt", str(self.ckpt), "--split-dir",
                                         str(self.split), "--split", "train", "--batch", "4",
                                         "--skins", "0.5", "--builders", "ase", "numpy",
                                         "--device", "cpu")
        self.assertEqual((code, report["verdict"]), (1, "FAIL"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
