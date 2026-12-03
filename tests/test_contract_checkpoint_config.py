"""Stage v0.7.3 I4: contract tests can take the architecture stored in a checkpoint."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from contract_helpers import (CONTRACT_CKPT_ENV, RC, contract_config, contract_model, evaluate,
                              small_model, structure)
from src.apuf_invariant import APUFInvariant, model_from_config

NON_DEFAULT = dict(max_z=10, hidden=12, rank=3, radial_channels=5, cutoff=4.0, radial_scalars=True,
                   radial_species=True, angular_quadrupole=True, angular_species_rank=2)


class CheckpointConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        torch.manual_seed(23)
        cls.original = APUFInvariant(**NON_DEFAULT)
        with torch.no_grad():                      # make every tensor distinguishable from init
            for p in cls.original.parameters():
                p.add_(0.01 * torch.randn_like(p))
        cls.path = Path(cls.tmp.name) / "nondefault.pt"
        torch.save({"state_dict": cls.original.state_dict(), "config": NON_DEFAULT,
                    "code_version": "test"}, cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reconstructed_model_matches_saved_tensors_exactly(self):
        """Carrying assertion: torch.equal for every saved tensor after model_from_config."""
        saved = torch.load(self.path, map_location="cpu", weights_only=False)
        model = model_from_config(saved["config"])
        model.load_state_dict(saved["state_dict"], strict=True)
        state = model.state_dict()
        self.assertEqual(set(state), set(saved["state_dict"]))
        for key, tensor in saved["state_dict"].items():
            self.assertTrue(torch.equal(state[key], tensor), key)
            self.assertTrue(torch.equal(state[key], self.original.state_dict()[key]), key)
        self.assertEqual((model.hidden, model.rank, model.radial_channels, model.angular_species_rank,
                          model.cutoff), (12, 3, 5, 2, 4.0))
        atoms = structure(5)
        np.testing.assert_array_equal(evaluate(model.double(), atoms)[0].numpy(),
                                      evaluate(self.original.double(), atoms)[0].numpy())

    def test_contract_model_takes_the_checkpoint_architecture(self):
        """Catches: contract tests that keep the fixed small configuration.
        Carrying assertion: every parameter shape equals the checkpoint's."""
        with patch.dict(os.environ, {CONTRACT_CKPT_ENV: str(self.path)}):
            config, source = contract_config()
            with patch("sys.stdout"):
                model = contract_model(7)
        self.assertEqual(source, str(self.path))
        self.assertNotIn("cutoff", config)
        self.assertEqual(model.cutoff, RC)          # fixtures keep their own cutoff
        saved = torch.load(self.path, map_location="cpu", weights_only=False)["state_dict"]
        for key, tensor in model.state_dict().items():
            self.assertEqual(tensor.shape, saved[key].shape, key)
        self.assertEqual(model.state_dict()["low_rank"].shape, (11, 12, 3))

    def test_default_fallback_is_small_model(self):
        env = {k: v for k, v in os.environ.items() if k != CONTRACT_CKPT_ENV}
        with patch.dict(os.environ, env, clear=True), patch("sys.stdout"):
            model = contract_model(1501)
        reference = small_model(1501)
        for key, tensor in reference.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[key], tensor), key)

    def test_legacy_checkpoint_keeps_its_layout(self):
        legacy = dict(max_z=118, hidden=8, rank=2, radial_channels=2, cutoff=5.0)
        path = Path(self.tmp.name) / "legacy.pt"
        torch.save({"state_dict": model_from_config(legacy).state_dict(), "config": legacy}, path)
        config, _ = contract_config(str(path))
        self.assertEqual((config["angular_species_rank"], config["radial_scalars"]), (0, False))
        with patch("sys.stdout"):
            model = contract_model(3, path=str(path))
        saved = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        self.assertEqual(set(model.state_dict()), set(saved))


if __name__ == "__main__":
    unittest.main(verbosity=2)
