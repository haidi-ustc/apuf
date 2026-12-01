"""Regression cases for evidence, exit status, and the audit-to-manifest link."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import audit_labels, prepare_dataset


def field(values):
    return " ".join(str(x) for x in values)


def volume_series(species="Li", stress_scale=1., stress_unit="eV/A^3", sign="tensile_positive",
                  tensor_key="stress"):
    """dE/dV = (V-50)/100, with separately written, distinguishable shears."""
    frames = []
    for volume in range(42, 60, 2):
        mean = (volume - 50) / 100
        energy = -4 + (volume - 50) ** 2 / 200
        xx, yy, zz = mean - .02, mean, mean + .02
        xy, xz, yz = .005, -.007, .009
        scale = stress_scale * volume if tensor_key == "virial" else stress_scale
        tensor = [scale * x for x in (xx, xy, xz, xy, yy, yz, xz, yz, zz)]
        voigt = [scale * x for x in (xx, yy, zz, yz, xz, xy)]
        frames.append(
            f'2\nLattice="2 0 0 0 5 0 0 0 {volume / 10}" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:forces:R:3:id:I:1:force_id:I:1 '
            f'energy={energy} energy_unit=eV energy_normalization=total '
            'energy_per_atom_range_eV="-2.1 -1.7" force_unit=eV/A '
            f'{tensor_key}="{field(tensor)}" {tensor_key}_voigt="{field(voigt)}" '
            'stress_voigt_order="xx yy zz yz xz xy" stress_shear_factor=1 '
            f'stress_unit={stress_unit} stress_sign={sign}\n'
            f'{species} 0 0 0 0.1 0 0 11 11\n{species} 1 1 1 -0.1 0 0 13 13\n'
        )
    return "".join(frames)


class LabelAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "source.data"
        self.output = self.work / "audit.json"

    def run_audit(self, path, expected):
        code = audit_labels.main([str(path), "--json", str(self.output)])
        self.assertEqual(code, expected, self.output.with_suffix(".md").read_text())
        self.assertTrue(self.output.with_suffix(".md").stat().st_size)
        return json.loads(self.output.read_text())

    def test_resolved_slope_and_source_bound_manifest(self):
        self.source.write_text(volume_series().replace("energy_normalization=total ", ""))
        report = self.run_audit(self.source, 0)
        entry, = report["files"]
        self.assertEqual(entry["status"], "resolved")
        group, = entry["groups"]
        self.assertAlmostEqual(group["slope_trace_over_dEdV"], 1.)
        self.assertAlmostEqual(group["correlation"], 1.)
        self.assertEqual(group["sign"], "tensile_positive")
        self.assertEqual(entry["conversion"]["energy"]["normalization"], "total")
        self.assertEqual(entry["conversion"]["stress"]["shear_factor"], 1)
        split = self.work / "split"
        with patch("sys.argv", ["prepare_dataset", "--input", str(self.source),
                                "--out-dir", str(split), "--no-mattersim-tools",
                                "--audit-json", str(self.output)]):
            prepare_dataset.main()
        manifest = json.loads((split / "dataset_manifest.json").read_text())
        record = manifest["label_audit"]
        self.assertEqual(record["audit_sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(record["conversion"], entry["conversion"])
        self.assertEqual(record["source_sha256"], manifest["source_sha256"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare_dataset.source_label_audit(self.output, "0" * 64)

    def test_conflicting_shear_and_order_evidence(self):
        data = volume_series()
        for label, bad in [
            ("shear", data.replace("stress_shear_factor=1", "stress_shear_factor=2")),
            ("axes", data.replace("xx yy zz yz xz xy", "xx yy zz xy xz yz")),
            ("row", data.replace("0 11 11\n", "0 11 13\n")),
        ]:
            with self.subTest(label=label):
                self.source.write_text(bad)
                self.assertEqual(self.run_audit(self.source, 2)["files"][0]["status"], "unresolved")

    def test_missing_units_keep_conditional_fit_and_bad_forces_visible(self):
        data = volume_series().replace("energy_unit=eV ", "").replace("force_unit=eV/A ", "")
        self.source.write_text(data.replace("0.1 0 0 11", "nan inf 0 11"))
        entry, = self.run_audit(self.source, 2)["files"]
        group, = entry["groups"]
        self.assertAlmostEqual(group["slope_trace_over_dEdV"], 1.)
        self.assertEqual(group["status"], "unresolved")
        self.assertIsNone(entry["conversion"]["energy"]["unit"])
        components = entry["frames"][0]["forces"]["components"]
        self.assertEqual((components["nan"], components["inf"]), (1, 1))

    def test_incompatible_composition_verdicts(self):
        scale = -1602.1766208
        self.source.write_text(volume_series() + volume_series("Na", scale, "kBar", "compressive_positive"))
        entry, = self.run_audit(self.source, 2)["files"]
        groups = {next(iter(g["composition"])): g for g in entry["groups"]}
        self.assertAlmostEqual(groups["Na"]["slope_trace_over_dEdV"], scale)
        self.assertEqual(groups["Na"]["unit"], "kBar")
        self.assertEqual(groups["Na"]["sign"], "compressive_positive")
        self.assertEqual(groups["Li"]["sign"], "tensile_positive")
        self.assertIsNone(entry["conversion"]["stress"]["unit"])

    def test_virial_needs_each_frames_volume(self):
        self.source.write_text(volume_series(stress_scale=-1., stress_unit="eV",
                                             sign="compressive_positive", tensor_key="virial"))
        entry, = self.run_audit(self.source, 0)["files"]
        group, = entry["groups"]
        self.assertAlmostEqual(group["virial_hypothesis"]["slope"], -1.)
        self.assertEqual(group["convention"], "compressive_positive_virial_eV")
        self.assertEqual(entry["conversion"]["stress"]["conversion_to_tensile_eV_per_A3"],
                         "-virial / abs(det(cell_A))")

    def test_directory_keeps_short_groups_and_truncation_visible(self):
        split = self.work / "split"
        split.mkdir()
        frame = "\n".join(volume_series().splitlines()[:4]) + "\n"
        for name in ("train", "valid", "test"):
            (split / f"{name}.extxyz").write_text(frame)
        short = self.run_audit(split, 2)
        self.assertEqual(len(short["files"]), 3)
        (split / "test.extxyz").write_text(frame + "2\n")
        bad = self.run_audit(split, 1)
        self.assertIn("error", [item["status"] for item in bad["files"]])
