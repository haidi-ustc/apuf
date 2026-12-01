"""Regression coverage for the v0.7.2 checkpoint and metric contracts."""
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train_apuf
from src.apuf_invariant import model_from_config


class CheckpointTests(unittest.TestCase):
    def test_trainer_round_trip(self):
        sample = Path(train_apuf.__file__).parent / "examples/Li.xyz"
        with tempfile.TemporaryDirectory() as directory:
            split = Path(directory) / "one.extxyz"
            with sample.open() as stream:
                count = stream.readline()
                split.write_text(count + "".join(stream.readline() for _ in range(int(count) + 1)))
            out = Path(directory) / "model.pt"
            argv = ["train_apuf.py", "--train", str(split), "--valid", str(split),
                    "--out", str(out), "--epochs", "1", "--device", "cpu", "--seed", "17",
                    "--hidden", "8", "--rank", "2", "--neighbor-skin", "0.37",
                    "--lambda-force", "2", "--stress-loss-unit", "eV_A3",
                    "--score-force-scale", "0.3"]
            with patch.object(sys, "argv", argv):
                train_apuf.main()
            saved = train_apuf.load_checkpoint(out, "cpu")
            model_from_config(saved["config"]).load_state_dict(saved["state_dict"])
            p = saved["provenance"]
            self.assertEqual(set(p["git"]), {"commit", "dirty"})
            self.assertEqual(p["package_version"], saved["code_version"])
            self.assertEqual((p["seed"], p["neighbor_skin_A"], p["neighbor_backend"]),
                             (17, 0.37, "sparse"))
            self.assertEqual(p["loss"]["lambda_force"], 2)
            self.assertEqual(p["loss"]["stress_loss_unit"], "eV_A3")
            self.assertEqual(p["selection"]["score_force_scale"], 0.3)
            self.assertEqual(p["precision"]["dtype"], "torch.float32")
            self.assertEqual(p["split"]["train"], {
                "path": str(split), "sha256": hashlib.sha256(split.read_bytes()).hexdigest()})
            self.assertIsNone(p["split"]["test"])

    def test_legacy_five_key_payload(self):
        config = dict(max_z=118, hidden=64, rank=8, radial_channels=4, cutoff=5.0,
                      radial_scalars=True, radial_species=True, angular_quadrupole=True,
                      angular_species_rank=4)
        weights = model_from_config(config).state_dict()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save(dict(state_dict=weights, config=config, history=[{"epoch": 22}],
                            best_epoch=22, code_version="0.7.2"), path)
            saved = train_apuf.load_checkpoint(path, "cpu")
        self.assertIsNone(saved["provenance"])
        model = model_from_config(saved["config"])
        model.load_state_dict(saved["state_dict"], strict=True)
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, weights[key]))

    def test_missing_git_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory).resolve() / "outside_repo"
            cwd.mkdir()
            with patch.dict(os.environ, {"PATH": os.environ["PATH"],
                                         "GIT_CEILING_DIRECTORIES": str(cwd.parent)}, clear=True):
                self.assertEqual(train_apuf.git_identity(cwd),
                                 {"commit": "unknown", "dirty": "unknown"})

    def test_non_dict_checkpoint(self):
        with patch.object(torch, "load", return_value=[]):
            with self.assertRaisesRegex(TypeError, "checkpoint.*dict"):
                train_apuf.load_checkpoint("unused.pt", "cpu")


class MetricTests(unittest.TestCase):
    def test_shear_counts_once_in_six_component_report(self):
        stress = torch.tensor([[0., 3., 0.], [3., 0., 0.], [0., 0., 0.]])
        item = dict.fromkeys(("z", "pos", "cell", "pbc", "image_shifts", "edge_index", "edge_shifts"))
        item.update(natoms=1, energy=torch.zeros(()), force=torch.zeros(1, 3),
                    stress=torch.zeros(3, 3))
        unlabelled = dict(item, stress=None)
        predictions = [(item["energy"], item["force"], stress),
                       (item["energy"] + 2, item["force"], None)]
        with patch.object(train_apuf, "energy_force_stress", side_effect=predictions):
            metrics = train_apuf.evaluate(torch.nn.Identity(), [item, unlabelled], torch.device("cpu"),
                                          include_symmetric_stress=True)
        self.assertAlmostEqual(metrics["energy_mae_eV_atom"], 1.)
        self.assertAlmostEqual(metrics["stress_mae_six_eV_A3"], 3 / 6)
        self.assertAlmostEqual(metrics["stress_mae_eV_A3"], 6 / 9)
