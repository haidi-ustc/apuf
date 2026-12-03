"""Stage v0.7.3 I3.3: bootstrap resamples the split builder's units, never single frames."""
import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import group_bootstrap as gb

COLUMNS = ("split", "index", "natoms", "config", "skin_A", "builder", "label_energy_per_atom_eV",
           "energy_residual_eV_atom", "force_mae_eV_A", "force_components", "force_label_abs_mean_eV_A",
           "stress_mae_eV_A3", "stress_components", "stress_label_abs_mean_eV_A3", "edges")


class GroupBootstrapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def split(self, groups, test, near=()):
        n = len(groups)
        card = {"schema_version": 1, "structure_count": n,
                "grouping": {"group_id": groups, "group_id_merged": groups, "merge_rule": "fixture",
                             "block_structure": {}},
                "duplicates": {"exact_hash_classes": [], "byte_identical_pairs": 0,
                               "near_pairs": [list(p) for p in near], "near_pairs_truncated": False,
                               "pairs_below_tolerance": len(near), "cross_size_pairs": [],
                               "cross_size_pairs_truncated": False, "cross_size_pairs_below_tolerance": 0}}
        card_path = self.root / "card.json"
        card_path.write_text(json.dumps(card))
        split_dir = self.root / "split"
        split_dir.mkdir(exist_ok=True)
        rest = [i for i in range(n) if i not in test]
        manifest = {"card_sha256": hashlib.sha256(card_path.read_bytes()).hexdigest(),
                    "split_field": "group_id_merged", "structure_count": n, "regime": "grouped",
                    "assignment": {"train": rest, "valid": [], "test": sorted(test)}}
        (split_dir / "manifest.json").write_text(json.dumps(manifest))
        return split_dir, card_path

    def csv(self, name, force, energy=None, label_energy=None, rows=None):
        path = self.root / name
        count = len(force) if rows is None else rows
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for i in range(count):
                w.writerow({"split": "test", "index": i, "natoms": 2, "config": 0, "skin_A": 0.5,
                            "builder": "ase",
                            "label_energy_per_atom_eV": -2.0 if label_energy is None else label_energy[i],
                            "energy_residual_eV_atom": 0.0 if energy is None else energy[i],
                            "force_mae_eV_A": force[i], "force_components": 6,
                            "force_label_abs_mean_eV_A": 1.0, "stress_mae_eV_A3": 0.0,
                            "stress_components": 9, "stress_label_abs_mean_eV_A3": 0.01, "edges": 4})
        return path

    def run_tool(self, split_dir, card, *extra):
        out = self.root / "ci.json"
        with contextlib.redirect_stdout(io.StringIO()):
            gb.main(["--split-dir", str(split_dir), "--card", str(card), "--split", "test",
                     "--resamples", "4000", "--seed", "0", "--json-out", str(out), *extra])
        return json.loads(out.read_text())

    def test_whole_groups_are_resampled(self):
        """Catches: frame-level resampling. One group of nine perfect frames and one group of a
        single bad frame: drawing both units from the bad group (p = 1/4) gives force MAE 10,
        so the 97.5 % bound is 10; frame resampling would put it near 3.
        Carrying assertion: high > 9."""
        split_dir, card = self.split([0] * 9 + [1], test=range(10))
        path = self.csv("a.csv", [0.0] * 9 + [10.0])
        report = self.run_tool(split_dir, card, "--per-frame", f"A={path}")
        self.assertEqual((report["frames"], report["units"]), (10, 2))
        force = report["models"]["A"]["force"]
        self.assertAlmostEqual(force["value"], 1.0)
        self.assertGreater(force["high"], 9.0)
        self.assertEqual(force["low"], 0.0)

    def test_duplicate_links_merge_units_like_the_split_builder(self):
        """Carrying assertion: a near-duplicate pair joins groups 0 and 1, giving 2 units, not 3."""
        split_dir, card = self.split([0, 0, 1, 1, 2, 2], test=range(6), near=[(1, 2, 0.0)])
        path = self.csv("a.csv", [1.0] * 6)
        self.assertEqual(self.run_tool(split_dir, card, "--per-frame", f"A={path}")["units"], 2)

    def test_paired_differences_means_and_ratios(self):
        split_dir, card = self.split([0, 1, 2, 3], test=range(4))
        a = self.csv("a.csv", [1.0, 2.0, 3.0, 4.0], energy=[0.1, -0.1, 0.2, 0.0],
                     label_energy=[-2.5, -1.5, -2.0, -3.0])
        b = self.csv("b.csv", [1.0, 2.0, 3.0, 4.0], energy=[0.1, -0.1, 0.2, 0.0],
                     label_energy=[-2.5, -1.5, -2.0, -3.0])
        constant = self.root / "denom.json"
        constant.write_text(json.dumps({"constant_eV_per_atom": -2.0}))
        report = self.run_tool(split_dir, card, "--per-frame", f"A={a}", "--per-frame", f"B={b}",
                               "--mean", "AB=A,B", "--constant-json", str(constant))
        diff = report["paired_differences"]["B - A"]["force"]
        self.assertEqual((diff["value"], diff["low"], diff["high"]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(report["models"]["AB"]["force"]["value"], 2.5)
        # energy ratio = sum|residual| / sum|label - c| = 0.4 / 2.0
        self.assertAlmostEqual(report["models"]["A"]["energy_ratio"]["value"], 0.2)
        self.assertAlmostEqual(report["models"]["A"]["force_ratio"]["value"], 2.5)

    def test_refuses_foreign_card_and_incomplete_rows(self):
        split_dir, card = self.split([0, 1, 2], test=range(3))
        short = self.csv("short.csv", [1.0, 1.0, 1.0], rows=2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool(split_dir, card, "--per-frame", f"A={short}")
        full = self.csv("full.csv", [1.0, 1.0, 1.0])
        card.write_text(card.read_text() + " ")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool(split_dir, card, "--per-frame", f"A={full}")

    def test_statistics_pool_like_the_evaluator(self):
        sums = {"energy_abs": np.array([1.0, 3.0]), "energy_votes": np.array([1.0, 1.0]),
                "force_sum": np.array([6.0, 0.0]), "force_votes": np.array([6.0, 18.0]),
                "stress_sum": np.array([0.0, 0.0]), "stress_votes": np.array([0.0, 0.0])}
        out = gb.statistics(sums, np.array([[1.0, 1.0]]))
        self.assertEqual(out["energy"][0], 2.0)
        self.assertEqual(out["force"][0], 0.25)        # component-weighted, not frame mean
        self.assertTrue(np.isnan(out["stress"][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
