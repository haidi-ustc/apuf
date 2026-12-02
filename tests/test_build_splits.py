"""Split policies on small, indexed extxyz files with controlled card evidence."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tools import build_splits as splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "source.xyz"
        self.card = self.root / "card.json"

    def fixture(self, groups, sizes=None, pressures=None, volumes=None, near=(), exact=(), cross=(), merged=None, energies=None):
        records = []
        for i in range(len(groups)):
            n = sizes[i] if sizes else 2
            p = pressures[i] if pressures else i + 1
            v = volumes[i] if volumes else 20 + i
            records.append(f'{n}\nProperties=species:S:1:pos:R:3:forces:R:3 energy={(energies[i] if energies is not None else i)*n} id={i} '
                           f'Lattice="{v} 0 0 0 1 0 0 0 1" stress="{-3*p} 0 0 99 0 0"\n'
                           + "".join(f'Li {a} {i} 0 {i} 2 -3\n' for a in range(n)))
        self.records = [r.encode() for r in records]
        self.data.write_bytes(b"".join(self.records))
        self.evidence = {
            "schema_version": 1, "structure_count": len(groups),
            "compositions": [{"counts": {"Li": n}, "frames": k}
                             for n, k in Counter(sizes or [2]*len(groups)).items()],
            "original_sha256": {"value": hashlib.sha256(self.data.read_bytes()).hexdigest()},
            "grouping": {"group_id": groups, "group_id_merged": groups if merged is None else merged,
                         "merge_rule": "fixture", "block_structure": {}},
            "duplicates": {"cross_size_pairs": cross, "cross_size_pairs_truncated": False,
                           "cross_size_pairs_below_tolerance": len(cross), "exact_hash_classes": exact, "near_pairs": near,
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
        self.assertEqual(manifest["assignment"], assignment)
        for part, indices in assignment.items():
            self.assertEqual((dest / (part + ".extxyz")).read_bytes(),
                             b"".join(self.records[i] for i in indices))
        return assignment, manifest

    def test_extreme_family_in_train_and_measured_distributions(self):
        groups = [0]*12 + list(range(1, 89))
        energies = [.2]*12 + [-.1, .1]*44
        self.fixture(groups, energies=energies)
        a, m = self.build("grouped")
        self.assertTrue(set(range(12)).issubset(a["train"]))
        self.assertTrue(m["selected_on_label_values"])
        self.assertEqual([len(a[s]) for s in splits.SPLITS], [80, 10, 10])
        for s, ii in a.items():
            measured = m["representativeness"]["splits"][s]
            e = np.array(energies)[ii]
            self.assertAlmostEqual(measured["energy_per_atom"]["mean"], e.mean())
            self.assertAlmostEqual(measured["energy_per_atom"]["std"], e.std())
            np.testing.assert_allclose(measured["energy_per_atom"]["quantiles"],
                                       np.percentile(e, [5, 25, 50, 75, 95]))
            np.testing.assert_allclose(measured["number_density"]["quantiles"],
                                       np.percentile([2/(20+i) for i in ii], [5, 25, 50, 75, 95]))
            f = np.array([[i, 2, 3] for i in ii for _ in range(2)])
            np.testing.assert_allclose(measured["abs_force_component"]["quantiles"],
                                       np.percentile(f, [5, 25, 50, 75, 95]))
            self.assertAlmostEqual(measured["abs_force_component"]["mean"], f.mean())
            self.assertEqual(measured["atom_count_histogram"], {"2": len(ii)})
            if s != "train":
                self.assertLessEqual(max(Counter(groups[i] for i in ii).values()), len(ii)/5)
                training = np.array(energies)[a["train"]]
                self.assertLessEqual(abs(e.mean() - training.mean()), .1)
                self.assertAlmostEqual(m["representativeness"]["comparisons"][s]["std_ratio"],
                                       e.std()/training.std())
        # Re-read physical members even if the cached manifest claims something else.
        out = self.root / "out"
        (out / "manifest.json").unlink()
        with redirect_stdout(StringIO()) as buf:
            splits.main(["--report-only", str(out)])
        self.assertEqual(json.loads(buf.getvalue())["splits"], m["representativeness"]["splits"])

    def test_impossible_quota_and_energy_override_are_independent(self):
        self.fixture([i//10 for i in range(100)])
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped", "bad", "--allow-unrepresentative")
        self.assertIn("quota", err.getvalue())
        self.assertFalse((self.root / "bad").exists())
        self.fixture([0]*20 + list(range(1, 81)), energies=[10]*20 + [0]*80)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped", "bad")
        self.assertIn("std_ratio", err.getvalue())
        self.assertIn("abs_force_component", err.getvalue())
        self.assertFalse((self.root / "bad").exists())
        _, m = self.build("grouped", "override", "--allow-unrepresentative")
        guard = m["representativeness"]
        self.assertEqual(guard["mode"], "override")
        self.assertEqual(guard["comparisons"]["valid"]["std_ratio"], 0.)
        self.assertIn("mean_difference", guard["comparisons"]["valid"]["violations"])

    def test_chronological_energy_override_cannot_bypass_group_cap(self):
        groups = [i//10 for i in range(50)]
        self.fixture(groups, energies=([0]*8 + [1, 2])*5)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("chronological")
        diagnostic = json.loads(err.getvalue().split("unrepresentative split: ")[1])
        for role in ("valid", "test"):
            self.assertEqual(diagnostic["comparisons"][role]["violations"], ["mean_difference"])
            self.assertIsNone(diagnostic["comparisons"][role]["std_ratio"])
        _, m = self.build("chronological", "override", "--allow-unrepresentative")
        self.assertEqual(m["selection_guards"]["largest_group_share"], {"valid": .2, "test": .2})
        self.assertEqual(m["representativeness"]["mode"], "override")
        self.fixture([0]*30 + [1]*10 + [2]*10, energies=[0]*50)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("chronological", "refused", "--allow-unrepresentative")
        report = json.loads(err.getvalue().split("selection guards: ")[1])
        self.assertIn("valid_group_share", report["selection_guards"]["violations"])
        self.assertEqual(report["representativeness"]["splits"]["valid"]["energy_per_atom"]["mean"], 0.)
        self.assertFalse((self.root / "refused").exists())

    def test_grouped_audits_naive_assignment_and_shuffles_reproducibly(self):
        groups = list(range(50))*3
        self.fixture(groups, near=[[1, 51, .008]], energies=np.arange(150)*.001)
        naive = {"train": list(range(120)), "valid": list(range(120, 135)), "test": list(range(135, 150))}
        with self.assertRaisesRegex(ValueError, "overlap"):
            splits.audit_assignment(naive, "grouped", groups, self.evidence["duplicates"])
        a, manifest = self.build("grouped", "a", "--seed", "7")
        b, _ = self.build("grouped", "b", "--seed", "7")
        c, _ = self.build("grouped", "c", "--seed", "13")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual((self.root / "a/manifest.json").read_bytes(),
                         (self.root / "b/manifest.json").read_bytes())
        self.assertEqual({k: len(v) for k, v in a.items()}, {"train": 120, "valid": 15, "test": 15})
        self.assertEqual(manifest["leakage"]["overlapping_groups"], [])
        self.assertEqual(manifest["leakage"]["near_pairs_checked"], 1)
        ref = manifest["reference_energy_per_atom"]
        self.assertEqual(ref["basis"], "train_only")
        self.assertAlmostEqual(ref["values"]["Li2"], sum(a["train"])*.001/120)

    def test_grouped_stratification_preserves_representable_size_and_formula_shares(self):
        groups = [g for g in range(100) for _ in range(2 if g < 50 else 4)]
        self.fixture(groups, [2 if g < 50 else 8 for g in groups], energies=np.arange(len(groups))*.001)
        _, m = self.build("grouped", "balanced", "--seed", "42")
        for part, copies in (("train", 40), ("valid", 5), ("test", 5)):
            self.assertEqual(m["splits"][part]["compositions"], {"Li2": 2*copies, "Li8": 4*copies})
            self.assertEqual(m["splits"][part]["group_size_histogram"], {"2": copies, "4": copies})

    def test_chronological_checks_each_group_in_file_order(self):
        groups = [g + 4*k for k in range(5) for g in [0, 1]*10 + [2, 3, 3]]
        self.fixture(groups, near=[[0, 2, .002]])
        a, m = self.build("chronological", "out", "--allow-unrepresentative")
        self.assertEqual(a["valid"], [i + 23*k for k in range(5) for i in [16, 17]])
        self.assertEqual(a["test"], [i + 23*k for k in range(5) for i in [18, 19, 22]])
        self.assertEqual(m["leakage"]["overlapping_groups"], [g+4*k for k in range(5) for g in [0, 1, 3]])
        self.assertEqual(m["leakage"]["near_pairs_crossing"], 0)

    def test_crossing_near_and_cross_size_evidence_reported_together(self):
        self.fixture([0]*10, sizes=[2]*9+[4], near=[[7, 8, .001]], cross=[[8, 9, 0]])
        assignment = self.root / "bad.json"
        assignment.write_text(json.dumps({"train": list(range(8)), "valid": [8], "test": [9]}))
        dest = self.root / "bad"
        run = subprocess.run([sys.executable, splits.__file__, str(self.data), "--card",
                              str(self.card), "--regime", "chronological", "--audit-assignment", str(assignment)],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('"near_pairs_crossing": 1', run.stderr)
        self.assertIn('"crossing_cross_size_pairs": [[8, 9, 0]]', run.stderr)
        self.assertIn('"valid-test": 1', run.stderr)
        self.assertFalse(dest.exists())

    def test_cross_size_alone_causes_nonzero_exit(self):
        groups = list(range(10))
        self.fixture(groups, sizes=[2]*9+[4], cross=[[1, 9, 0.0]])
        assignment = self.root / "leaking.json"
        assignment.write_text(json.dumps({"train": list(range(8)), "valid": [8], "test": [9]}))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as status:
            splits.main([str(self.data), "--card", str(self.card), "--regime", "grouped",
                         "--audit-assignment", str(assignment)])
        self.assertNotEqual(status.exception.code, 0)
        report = json.loads(err.getvalue().split("error: leakage: ")[1])
        self.assertEqual(report["crossing_cross_size_pairs"], [[1, 9, 0]])
        self.assertEqual(report["overlapping_group_count"], 0)
        self.assertEqual(report["near_pairs_crossing"], 0)
        self.assertEqual(report["exact_classes_crossing"], 0)
        self.assertCountEqual(report["selection_guards"]["violations"], ["valid_group_share", "test_group_share"])

    def test_grouped_links_duplicate_endpoints_across_base_groups(self):
        groups = list(range(60))
        self.fixture(groups, energies=np.arange(60)*.001, near=[[0, 1, 0], [1, 11, .007]], exact=[[0, 1]])
        a, _ = self.build("grouped", "out", "--split-field", "group_id")
        part = next(v for v in a.values() if 1 in v)
        self.assertTrue({0, 11}.issubset(part))

    def test_composition_holdout_counts_mixed_groups_and_all_candidates(self):
        sizes = [16]*6 + [32, 32, 32, 8, 12, 4, 4, 4]
        groups = [0, 0, 1, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8, 9]
        self.fixture([g+10*k for k in range(10) for g in groups], sizes*10)
        a, m = self.build("composition_holdout")
        self.assertEqual(a["test"], [i+14*k for k in range(10) for i in range(7)])
        policy = m["policy"]
        self.assertEqual(policy["held_out_formulas"], ["Li16"])
        self.assertEqual(policy["mixed_groups_moved"], [10*k for k in range(10)])
        candidates = {tuple(c["formulas"]): c for c in policy["candidates"]}
        for choice, count in [(("Li16",), 7), (("Li32",), 5), (("Li8", "Li12"), 2)]:
            self.assertEqual(candidates[choice]["split_sizes"]["test"], count*10)
        self.assertNotIn("Li16", m["reference_energy_per_atom"]["values"])

    def test_environment_threshold_excludes_reserved_groups_and_detects_both_tails(self):
        groups = list(range(60))
        self.fixture(groups)
        _, pilot = self.build("environment_ood", "pilot", "--ratios", ".5/.25/.25", "--upper-axis", "pressure")
        eligible = set(pilot["policy"]["training_eligible_indices"])
        reserved = sorted(set(groups) - eligible)
        high = reserved[1:]
        low_density = min(eligible)
        pressures = [1000 if i in high else 2 for i in groups]
        volumes = [40 if i == low_density else 20 for i in groups]
        self.fixture(groups, pressures=pressures, volumes=volumes)
        a, m = self.build("environment_ood", "tails", "--ratios", ".5/.25/.25", "--upper-axis", "pressure")
        policy = m["policy"]
        self.assertGreater(len(high), len(groups)*.1)  # all-frame p90 would be 1000
        self.assertEqual(policy["pressure_p90"], 2)
        self.assertAlmostEqual(policy["number_density_p10"], .1)
        self.assertEqual(set(a["test"]), set(high + [low_density]))
        self.assertEqual(policy["excluded_count"], len(a["test"]))
        self.assertEqual(m["leakage"]["held_out_outside_test"], 0)

    def test_whole_validation_pool_in_tail_still_leaves_selection_data(self):
        groups = list(range(50))
        self.fixture(groups)
        _, pilot = self.build("environment_ood", "pilot", "--upper-axis", "pressure", "--no-low-density")
        eligible = set(pilot["policy"]["training_eligible_indices"])
        self.fixture(groups, pressures=[1 if i in eligible else 100 for i in groups])
        assignment, m = self.build("environment_ood", "all_reserved_high", "--upper-axis", "pressure", "--no-low-density")
        self.assertEqual(m["policy"]["pressure_p90"], 1)
        self.assertEqual(set(assignment["test"]), set(groups) - eligible)
        self.assertTrue(assignment["valid"])

    def test_density_selects_without_stress_and_quarantines_each_collateral_frame(self):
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
        expected = {i for i, v in enumerate(volumes) if 2/v > hi or 2/v < lo}
        self.assertEqual(set(assignment["test"]), expected)
        self.assertEqual(set(assignment["quarantine"]), {i ^ 1 for i in expected})
        self.assertFalse(manifest["selected_on_label_values"])
        self.assertGreater(policy["collateral_frames"], 0)
        self.assertEqual(set(manifest["leakage"]["test_quarantine_shared_groups"]),
                         {groups[i] for i in expected})
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("environment_ood", "no_stress", "--upper-axis", "pressure")
        self.assertIn("axis unavailable", err.getvalue())

    def test_misplaced_holdout_detected_even_with_clean_group_boundaries(self):
        self.fixture([0, 1, 2])
        for regime in ("composition_holdout", "environment_ood"):
            with self.subTest(regime=regime), self.assertRaisesRegex(
                    ValueError, '"held_out_outside_test": 1'):
                assignment = {"train": [0], "valid": [1], "test": [2]}
                if regime == "environment_ood":
                    assignment["quarantine"] = []
                splits.audit_assignment(assignment,
                                        regime, [0, 1, 2], self.evidence["duplicates"], held=[1])

    def test_historical_benchmark_cross_size_contamination(self):
        root = Path(splits.__file__).resolve().parents[1]
        card = json.loads((root / "reports/s17_li_card.json").read_bytes())
        historic = root / "results/three_model_common_v072/split/dataset_manifest.json"
        a = splits.read_assignment(historic)
        with self.assertRaisesRegex(ValueError, "leakage: ") as err:
            splits.audit_assignment(a, "grouped", card["grouping"]["group_id_merged"],
                                    card["duplicates"])
        report = json.loads(str(err.exception).split("leakage: ")[1])
        self.assertEqual(report["cross_size_zero_diff_pairs"], 3270)
        self.assertEqual(report["cross_size_crossings_by_split_pair"],
                         {"train-valid": 193, "train-test": 185, "valid-test": 0})
        self.assertEqual(report["cross_size_affected_frames"], {"train": 102, "valid": 41, "test": 43})
        self.assertEqual(len(report["crossing_cross_size_pairs"]), 378)

    def test_base_cuts_move_for_merged_near_and_exact_links(self):
        groups = [0]*4 + [1]*4 + [2]*20 + [3]*10
        self.fixture([g+4*k for k in range(5) for g in groups],
                     merged=[g+3*k for k in range(5) for g in [0]*8 + [1]*20 + [2]*10],
                     near=[[a+38*k, b+38*k, d] for k in range(5) for a,b,d in [(23, 24, .01), (24, 25, 0)]],
                     exact=[[24+38*k, 25+38*k] for k in range(5)])
        a, m = self.build("chronological", "out", "--allow-unrepresentative")
        self.assertTrue(set(range(8)).issubset(a["train"]))
        self.assertTrue({23, 24, 25}.issubset(a["train"]))
        self.assertEqual(a["test"], [i+38*k for k in range(5) for i in [26, 27, 37]])
        self.assertEqual(m["policy"]["test_horizon"]["histogram"], {"1": 5, "2": 10})
        self.assertEqual(m["policy"]["test_horizon"]["median"], 2)

    def test_elemental_reference_on_unseen_formula_and_train_only_tensor_statistics(self):
        sizes = [1]*20 + [2]*10
        self.fixture(list(range(30)), sizes)
        for i, record in enumerate(self.records):
            # Score HLi with coefficients learned from pure H and Li. Held-out
            # energies deliberately disagree; including them would alter both mu.
            h = i < 10 or i >= 20
            if h:
                record = record.replace(b"\nLi ", b"\nH ", 1)
            energy = -2 if i < 10 else 5 if i < 20 else 999
            record = re.sub(rb"energy=\d+", f"REF_energy={energy}".encode(), record)
            matrix = f"{i} 6 5 6 {2*i} 4 5 4 {3*i}"
            self.records[i] = re.sub(rb'stress="[^"]+"', f'stress="{matrix}"'.encode(), record)
        self.data.write_bytes(b"".join(self.records))
        self.evidence["original_sha256"]["value"] = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.evidence["compositions"] = [{"counts": c, "frames": 10}
                                         for c in ({"H": 1}, {"Li": 1}, {"H": 1, "Li": 1})]
        self.card.write_text(json.dumps(self.evidence))
        a, m = self.build("composition_holdout", "ood", "--ratios", ".5/.25/.25", "--candidate", "HLi", "--candidate", "HLi+H")
        evidence = m["representativeness"]
        self.assertEqual(evidence["mode"], "composition_ood_report_only")
        self.assertCountEqual(evidence["comparisons"]["test"]["violations"], ["mean_difference", "std_ratio"])
        train = np.array(a["train"])
        ref = m["elemental_reference"]
        self.assertEqual(ref["elements"], ["H", "Li"])
        np.testing.assert_allclose([ref["values"]["H"], ref["values"]["Li"]], [-2, 5])
        self.assertEqual((ref["design_rank"], ref["frame_count"]), (2, len(train)))
        self.assertAlmostEqual(ref["residual_rms"], 0)
        self.assertEqual(ref["energy_keys"], {"REF_energy": len(train)})
        self.assertEqual(a["test"], list(range(20, 30)))
        self.assertIn("unsupported_reference", m["policy"]["candidates"][1]["rejection_reasons"])
        np.testing.assert_allclose(m["force_rms"]["values"], [np.sqrt(np.mean(train**2)), 2, 3])
        stress = m["stress_statistics"]["values"]
        np.testing.assert_allclose(stress["mean"], [train.mean()*k for k in (1, 2, 3)] + [4, 5, 6])
        np.testing.assert_allclose(stress["std"], [train.std()*k for k in (1, 2, 3)] + [0, 0, 0])
        for name, sha in m["tool_sha256"].items():
            self.assertEqual(sha, hashlib.sha256(Path(splits.__file__).with_name(name).read_bytes()).hexdigest())
        self.assertEqual(set(m["versions"]), {"ase", "python", "numpy"})

    def test_training_floor_and_test_group_share_are_independent_refusals(self):
        self.fixture(list(range(10)))
        a = {"train": [0, 1, 2], "valid": [3], "test": list(range(4, 10))}
        with self.assertRaisesRegex(ValueError, "training_floor"):
            splits.audit_assignment(a, "grouped", list(range(10)), self.evidence["duplicates"], minimum_train=4)
        groups = list(range(20))
        self.fixture(groups, volumes=[10]*3 + [20]*17)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("environment_ood", "refused", "--no-low-density")
        self.assertIn("test_group_share", err.getvalue())
        self.assertFalse((self.root / "refused").exists())

    def test_unavailable_requested_tail_and_incomplete_cross_size_evidence(self):
        self.fixture(list(range(50)), volumes=[10]*50)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("environment_ood", "missing_tail")
        self.assertIn("tail is empty", err.getvalue())
        del self.evidence["duplicates"]["cross_size_pairs"]
        self.card.write_text(json.dumps(self.evidence))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped", "missing_evidence")
        self.assertIn("duplicates.cross_size_pairs", err.getvalue())
        self.assertIn("regenerate", err.getvalue())
        self.evidence["duplicates"].update(cross_size_pairs=[], cross_size_pairs_truncated=True)
        self.card.write_text(json.dumps(self.evidence))
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build("grouped", "truncated")
        self.assertIn("--pair-limit", err.getvalue())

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
