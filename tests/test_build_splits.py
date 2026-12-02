"""Split policies on small, indexed extxyz files with controlled card evidence."""
from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import build_splits as splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "source.xyz"
        self.card = self.root / "card.json"

    def fixture(self, groups, sizes=None, pressures=None, volumes=None, near=(), exact=()):
        records = []
        for i in range(len(groups)):
            n = sizes[i] if sizes else 2
            p = pressures[i] if pressures else i + 1
            v = volumes[i] if volumes else 20
            records.append(f'{n}\nProperties=species:S:1:pos:R:3 energy={i*n} id={i} '
                           f'Lattice="{v} 0 0 0 1 0 0 0 1" stress="{-3*p} 0 0 99 0 0"\n'
                           + "".join(f'Li {a} {i} 0\n' for a in range(n)))
        self.records = [r.encode() for r in records]
        self.data.write_bytes(b"".join(self.records))
        self.evidence = {
            "schema_version": 1, "structure_count": len(groups),
            "original_sha256": {"value": hashlib.sha256(self.data.read_bytes()).hexdigest()},
            "grouping": {"group_id": groups, "group_id_merged": groups,
                         "merge_rule": "fixture", "block_structure": {}},
            "duplicates": {"exact_hash_classes": exact, "near_pairs": near,
                           "near_pairs_truncated": False, "pairs_below_tolerance": len(near),
                           "byte_identical_pairs": sum(len(c)*(len(c)-1)//2 for c in exact)},
        }
        self.card.write_text(json.dumps(self.evidence))

    def build(self, regime, dirname="out", *options):
        dest = self.root / dirname
        splits.main([str(self.data), "--card", str(self.card), "--regime", regime,
                     "--out", str(dest), *options])
        assignment = json.loads((dest / "assignment.json").read_bytes())
        manifest = json.loads((dest / "manifest.json").read_bytes())
        for part, indices in assignment.items():
            self.assertEqual((dest / (part + ".extxyz")).read_bytes(),
                             b"".join(self.records[i] for i in indices))
        return assignment, manifest

    def test_grouped_audits_naive_assignment_and_shuffles_reproducibly(self):
        groups = list(range(10))*3
        self.fixture(groups, near=[[1, 21, .008]])
        naive = {"train": list(range(24)), "valid": [24, 25, 26], "test": [27, 28, 29]}
        with self.assertRaisesRegex(ValueError, "overlap"):
            splits.audit_assignment(naive, "grouped", groups, self.evidence["duplicates"])
        a, manifest = self.build("grouped", "a", "--seed", "7")
        b, _ = self.build("grouped", "b", "--seed", "7")
        c, _ = self.build("grouped", "c", "--seed", "13")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual((self.root / "a/manifest.json").read_bytes(),
                         (self.root / "b/manifest.json").read_bytes())
        self.assertEqual({k: len(v) for k, v in a.items()}, {"train": 24, "valid": 3, "test": 3})
        self.assertEqual(manifest["leakage"]["overlapping_groups"], [])
        self.assertEqual(manifest["leakage"]["near_pairs_checked"], 1)
        ref = manifest["reference_energy_per_atom"]
        self.assertEqual(ref["basis"], "train_only")
        self.assertAlmostEqual(ref["values"]["Li2"], sum(a["train"])/24)

    def test_grouped_stratification_preserves_representable_size_and_formula_shares(self):
        groups = [g for g in range(20) for _ in range(2 if g < 10 else 4)]
        self.fixture(groups, [2 if g < 10 else 8 for g in groups])
        _, m = self.build("grouped", "balanced", "--seed", "42")
        for part, copies in (("train", 8), ("valid", 1), ("test", 1)):
            self.assertEqual(m["splits"][part]["compositions"], {"Li2": 2*copies, "Li8": 4*copies})
            self.assertEqual(m["splits"][part]["group_size_histogram"], {"2": copies, "4": copies})

    def test_chronological_checks_each_group_in_file_order(self):
        groups = [0, 1]*10 + [2, 3, 3]
        self.fixture(groups, near=[[0, 2, .002]])
        a, m = self.build("chronological")
        self.assertEqual(a["valid"], [16, 17])
        self.assertEqual(a["test"], [18, 19, 22])
        self.assertEqual(m["leakage"]["overlapping_groups"], [0, 1, 3])
        self.assertEqual(m["leakage"]["near_pairs_crossing"], 0)

    def test_crossing_near_and_exact_evidence_refused_before_publish(self):
        self.fixture([0]*10, near=[[7, 8, .001], [8, 9, 0]], exact=[[8, 9]])
        dest = self.root / "bad"
        run = subprocess.run([sys.executable, splits.__file__, str(self.data), "--card",
                              str(self.card), "--regime", "chronological", "--out", str(dest)],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('"near_pairs_crossing": 2', run.stderr)
        self.assertIn('"exact_classes_crossing": 1', run.stderr)
        self.assertFalse(dest.exists())

    def test_grouped_links_duplicate_endpoints_across_base_groups(self):
        groups = list(range(12))
        self.fixture(groups, near=[[0, 1, 0], [1, 11, .007]], exact=[[0, 1]])
        a, _ = self.build("grouped", "out", "--split-field", "group_id")
        part = next(v for v in a.values() if 1 in v)
        self.assertTrue({0, 11}.issubset(part))

    def test_composition_holdout_counts_mixed_groups_and_all_candidates(self):
        sizes = [16]*6 + [32, 32, 32, 8, 12, 4, 4, 4]
        groups = [0, 0, 1, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8, 9]
        self.fixture(groups, sizes)
        a, m = self.build("composition_holdout")
        self.assertEqual(a["test"], list(range(7)))
        policy = m["policy"]
        self.assertEqual(policy["held_out_formulas"], ["Li16"])
        self.assertEqual(policy["mixed_groups_moved"], [0])
        candidates = {tuple(c["formulas"]): c for c in policy["candidates"]}
        for choice, count in [(("Li16",), 7), (("Li32",), 5), (("Li8", "Li12"), 2)]:
            self.assertEqual(candidates[choice]["split_sizes"]["test"], count)
        self.assertNotIn("Li16", m["reference_energy_per_atom"]["values"])

    def test_environment_threshold_excludes_reserved_groups_and_detects_both_tails(self):
        groups = list(range(30))
        self.fixture(groups)
        _, pilot = self.build("environment_ood", "pilot", "--ratios", ".5/.25/.25")
        eligible = set(pilot["policy"]["training_eligible_indices"])
        reserved = sorted(set(groups) - eligible)
        high = reserved[1:]
        low_density = min(eligible)
        pressures = [1000 if i in high else 2 for i in groups]
        volumes = [40 if i == low_density else 20 for i in groups]
        self.fixture(groups, pressures=pressures, volumes=volumes)
        a, m = self.build("environment_ood", "tails", "--ratios", ".5/.25/.25")
        policy = m["policy"]
        self.assertGreater(len(high), len(groups)*.1)  # all-frame p90 would be 1000
        self.assertEqual(policy["pressure_p90"], 2)
        self.assertAlmostEqual(policy["number_density_p10"], .1)
        self.assertEqual(set(a["test"]), set(high + [low_density]))
        self.assertEqual(policy["excluded_count"], len(a["test"]))
        self.assertEqual(m["leakage"]["held_out_outside_test"], 0)

    def test_whole_validation_pool_in_tail_still_leaves_selection_data(self):
        groups = list(range(20))
        self.fixture(groups)
        _, pilot = self.build("environment_ood", "pilot")
        eligible = set(pilot["policy"]["training_eligible_indices"])
        self.fixture(groups, pressures=[1 if i in eligible else 100 for i in groups])
        assignment, m = self.build("environment_ood", "all_reserved_high")
        self.assertEqual(m["policy"]["pressure_p90"], 1)
        self.assertEqual(set(assignment["test"]), set(groups) - eligible)
        self.assertTrue(assignment["valid"])

    def test_density_fallback_and_group_closure(self):
        groups = [i for i in range(30) for _ in range(2)]
        volumes = [10 + i // 2 if i % 2 == 0 else 24 for i in range(60)]
        self.fixture(groups, volumes=volumes)
        self.records = [r.replace(b"stress=", b"unused_tensor=") for r in self.records]
        self.data.write_bytes(b"".join(self.records))
        self.evidence["original_sha256"]["value"] = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.card.write_text(json.dumps(self.evidence))
        assignment, manifest = self.build("environment_ood")
        policy = manifest["policy"]
        self.assertIsNone(policy["pressure_p90"])
        hi, lo = policy["number_density_p90"], policy["number_density_p10"]
        expected = {groups[i] for i, v in enumerate(volumes) if 2/v > hi or 2/v < lo}
        self.assertEqual(set(assignment["test"]), {i for i, g in enumerate(groups) if g in expected})
        self.assertGreater(policy["collateral_frames"], 0)

    def test_misplaced_holdout_detected_even_with_clean_group_boundaries(self):
        self.fixture([0, 1, 2])
        for regime in ("composition_holdout", "environment_ood"):
            with self.subTest(regime=regime), self.assertRaisesRegex(
                    ValueError, '"held_out_outside_test": 1'):
                splits.audit_assignment({"train": [0], "valid": [1], "test": [2]},
                                        regime, [0, 1, 2], self.evidence["duplicates"], held=[1])

    def test_fails_closed_for_wrong_source_or_truncated_pairs(self):
        self.fixture(list(range(10)))
        self.evidence["duplicates"]["near_pairs_truncated"] = True
        self.card.write_text(json.dumps(self.evidence))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped")
        self.assertIn("incomplete near_pairs", err.getvalue())
        self.data.write_bytes(self.data.read_bytes().replace(b"energy=", b"ENERGY="))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped")
        self.assertIn("SHA-256", err.getvalue())
        self.assertFalse((self.root / "out").exists())
