"""Stage s24 I1: eval-ckpt --per-frame-out exports the signed stress tensor, identity columns,
the seed-sd subcommand and provenance (torch; run on the GPU host)."""
import csv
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
from src.data_pipeline import load_ase_atoms, prepare_dataset
from tools.per_frame_schema import IDENTITY_COLUMNS, NINE, SIGNED_STRESS_COLUMNS
from tools.provenance import REQUIRED_KEYS

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diagnose_v071_s24", ROOT / "tools" / "diagnose_v071.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)
CONFIG = {"max_z": 118, "hidden": 8, "rank": 2, "radial_channels": 2, "cutoff": 5.0, "radial_scalars": True,
          "radial_species": True, "angular_quadrupole": True, "angular_species_rank": 2}


class SignedExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="apuf_s24_"))
        cls.split = cls.tmp / "split"
        prepare_dataset(ROOT / "examples" / "Li.xyz", cls.split, use_mattersim=False)
        n_valid = len(load_ase_atoms(str(cls.split / "valid.extxyz"))[0])
        cls.ids = list(range(100, 100 + n_valid))
        (cls.split / "manifest.json").write_text(json.dumps(
            {"split_field": "group_id_merged", "assignment": {"valid": cls.ids}}))
        cls.card = cls.tmp / "card.json"
        cls.card.write_text(json.dumps({"grouping": {"group_id_merged": [i // 3 for i in range(200)]}}))
        torch.manual_seed(3)
        cls.ckpt = cls.tmp / "m.pt"
        torch.save({"state_dict": APUFInvariant(**CONFIG).state_dict(), "config": CONFIG}, cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_tool(self, *argv):
        out = self.tmp / "report.json"
        with patch("sys.stdout", new_callable=io.StringIO):
            code = diagnose.main(list(argv) + ["--json-out", str(out)])
        return code, json.loads(out.read_text())

    def test_signed_columns_identity_and_magnitude_consistency(self):
        """Catches: abs() before export. Carrying assertions: signed entries reproduce the
        magnitude column, carry both signs, and rows carry frame id, group and density."""
        path = self.tmp / "frames.csv"
        code, report = self.run_tool("eval-ckpt", "--ckpt", str(self.ckpt), "--split-dir", str(self.split),
                                     "--split", "valid", "--skins", "0.5", "--device", "cpu",
                                     "--per-frame-out", str(path), "--card", str(self.card))
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(path.open()))
        self.assertTrue(set(SIGNED_STRESS_COLUMNS) | set(IDENTITY_COLUMNS) <= set(rows[0]))
        signs = set()
        for row in rows:
            if not int(row["stress_components"]):
                continue
            entries = [float(row[f"stress_res_{k}_eV_A3"]) for k in NINE]
            signs |= {np.sign(x) for x in entries}
            np.testing.assert_allclose(np.mean(np.abs(entries)), float(row["stress_mae_eV_A3"]), rtol=1e-12)
            hydro = (entries[0] + entries[4] + entries[8]) / 3
            np.testing.assert_allclose(float(row["stress_res_hydrostatic_eV_A3"]), hydro, rtol=1e-12, atol=1e-18)
        self.assertEqual(signs >= {-1.0, 1.0}, True)
        self.assertEqual([int(r["frame_id"]) for r in rows], self.ids)
        self.assertEqual([int(r["group"]) for r in rows], [i // 3 for i in self.ids])
        self.assertTrue(all(r["model"] == "apuf" for r in rows))
        self.assertTrue(all(float(r["density_atoms_A3"]) > 0 for r in rows))
        self.assertTrue(set(REQUIRED_KEYS) <= set(report["provenance"]))

    def test_seed_sd_subcommand(self):
        reports = []
        for seed in (3, 4, 5):
            torch.manual_seed(seed)
            ckpt = self.tmp / f"s{seed}.pt"
            torch.save({"state_dict": APUFInvariant(**CONFIG).state_dict(), "config": CONFIG}, ckpt)
            out = self.tmp / f"s{seed}.json"
            with patch("sys.stdout", new_callable=io.StringIO):
                diagnose.main(["eval-ckpt", "--ckpt", str(ckpt), "--split-dir", str(self.split), "--split",
                               "valid", "--skins", "0.5", "--device", "cpu", "--json-out", str(out)])
            reports.append(str(out))
        argv = ["seed-sd"] + [x for r in reports for x in ("--report", r)]
        code, result = self.run_tool(*argv)
        self.assertEqual(code, 0)
        self.assertEqual(result["runs"], 3)
        self.assertGreater(result["metrics"]["force"]["margin"], 0)
        with self.assertRaises(SystemExit):
            with patch("sys.stderr", new_callable=io.StringIO):
                diagnose.main(argv + ["--split", "test"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
