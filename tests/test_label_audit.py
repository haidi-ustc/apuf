"""Regression cases for evidence, exit status, and the audit-to-manifest link."""
import hashlib
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.stress_convention import LABEL_GATE_MIN_ABS_CORRELATION
from tools import audit_labels, prepare_dataset


def field(values):
    return " ".join(str(x) for x in values)


def volume_series(species="Li", stress_scale=1., stress_unit="eV/A^3", sign="tensile_positive",
                  tensor_key="stress", count=32, span=16., correlation=1., per_atom=False, natoms=2,
                  shear_factor=1):
    """Quadratic total energy, distinguishable shears, and a tunable hydrostatic fit.

    The centered quadratic stress perturbation is orthogonal to dE/dV on this
    symmetric volume grid. Its variance sets the absolute correlation while
    preserving the exact unperturbed regression slope.
    """
    frames = []
    volumes = [50. + span*(i/(count-1) - 0.5) for i in range(count)]
    slopes = [(v-50.)/100. for v in volumes]
    squares = [s*s for s in slopes]
    center = statistics.mean(squares)
    amplitude = statistics.pstdev(slopes)/statistics.pstdev(squares) * math.sqrt(1./correlation**2-1.)
    rows = (f'{species} 0 0 0 0.1 0 0 11 11\n{species} 1 1 1 -0.1 0 0 13 13\n' +
            "".join(f'{species} {i/natoms} 0 0 0 0 0 {20+i} {20+i}\n' for i in range(2, natoms)))
    for volume, slope, square in zip(volumes, slopes, squares):
        mean = slope + amplitude*(square-center)
        energy = -2 * natoms + (volume - 50) ** 2 / 200
        if per_atom:
            energy /= natoms
        xx, yy, zz = mean - .02, mean, mean + .02
        xy, xz, yz = .005, -.007, .009
        scale = stress_scale * volume if tensor_key == "virial" else stress_scale
        tensor = [scale * x for x in (xx, xy, xz, xy, yy, yz, xz, yz, zz)]
        voigt = [scale * x for x in (xx, yy, zz, shear_factor * yz, shear_factor * xz, shear_factor * xy)]
        frames.append(
            f'{natoms}\nLattice="2 0 0 0 5 0 0 0 {volume / 10}" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:forces:R:3:id:I:1:force_id:I:1 '
            f'energy={energy} energy_unit=eV energy_normalization=total '
            'energy_per_atom_range_eV="-2.1 -1.7" energy_per_atom_range_source="analytic fixture energy scale" '
            'force_unit=eV/A '
            f'{tensor_key}="{field(tensor)}" {tensor_key}_voigt="{field(voigt)}" '
            f'stress_layout=symmetric_3x3 stress_voigt_order="xx yy zz yz xz xy" stress_shear_factor={shear_factor} '
            f'stress_unit={stress_unit} stress_sign={sign}\n{rows}'
        )
    return "".join(frames)


def no_header_units(data):
    """Leave every label value unchanged while removing its inline unit claims."""
    for claim in ("energy_unit=eV ", "force_unit=eV/A ", "stress_unit=eV/A^3 "):
        data = data.replace(claim, "")
    return data


FIELDS = {"energy.unit", "energy.normalization", "force.unit", "force.atom_order", "stress.unit", "stress.sign",
          "stress.layout", "stress.shear_factor", "cell.handedness"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LabelAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "source.data"
        self.output = self.work / "audit.json"
        self.declaration = self.work / "label_declaration.json"

    def declare(self, stress_unit="eV/Angstrom^3", normalization="total", layout=True, shear=None):
        document = {
            "declaration": "synthetic-volume-series-v1",
            "source_sha256": digest(self.source),
            "declared": {
                "energy": {"unit": "eV", "normalization": normalization},
                "force": {"unit": "eV/Angstrom",
                          "components": "xyz, one vector per atom, in file atom order"},
                "stress": {"unit": stress_unit, "sign": "tensile-positive",
                           "layout": "symmetric 3x3 written as nine numbers in the extxyz header; transpose unobservable",
                           "shear": "tensor components (each off-diagonal counted as written, not doubled)"},
                "cell": {"unit": "Angstrom", "convention": "row-vector"},
            },
            "evidence": ["Analytic quadratic volume series with known pressure derivative"],
        }
        if not layout:
            del document["declared"]["stress"]["layout"]
        if shear is not None:
            document["declared"]["stress"]["shear"] = shear
        self.declaration.write_text(json.dumps(document, indent=2))
        return document["declaration"]

    def run_audit(self, path, expected, *args):
        code = audit_labels.main([str(path), "--json", str(self.output), *map(str, args)])
        md = self.output.with_suffix(".md")
        self.assertEqual(code, expected, md.read_text() if md.exists() else "No Markdown report")
        self.assertTrue(self.output.with_suffix(".md").stat().st_size)
        return json.loads(self.output.read_text())

    def test_resolved_slope_and_source_bound_manifest(self):
        data = no_header_units(volume_series()).replace("energy_normalization=total ", "")
        self.source.write_text(data.replace("stress_sign=tensile_positive", ""))
        declared_id = self.declare()
        report = self.run_audit(self.source, 0, "--declaration", self.declaration)
        entry, = report["files"]
        self.assertEqual(entry["status"], "declaration_only")
        self.assertEqual(report["status"], "declaration_only")
        self.assertEqual(entry["declaration"]["id"], declared_id)
        self.assertEqual(entry["declaration"]["sha256"], digest(self.declaration))
        verdicts = entry["field_verdicts"]
        self.assertTrue(FIELDS.issubset(verdicts))
        for field_name in FIELDS:
            with self.subTest(field=field_name):
                verdict = verdicts[field_name]
                self.assertEqual(verdict["status"], "declaration_only" if field_name == "force.unit" else "resolved")
                self.assertTrue(verdict["measured"])
        self.assertIsNone(verdicts["cell.handedness"]["declared"])
        self.assertEqual(entry["conversion"]["cell"]["handedness"], "right")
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
        self.assertEqual(record["audit_sha256"], digest(self.output))
        self.assertEqual(record["declaration_id"], declared_id)
        self.assertEqual(record["declaration_sha256"], digest(self.declaration))
        self.assertEqual(record["field_verdicts"], verdicts)
        self.assertEqual(record["conversion"], entry["conversion"])
        self.assertEqual(record["source_sha256"], manifest["source_sha256"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare_dataset.source_label_audit(self.output, "0" * 64)

    def test_external_declarations_cannot_overrule_contradictory_measurements(self):
        examples = [
            ("stress.unit", volume_series(stress_scale=160.21766208), "eV/Angstrom^3", "total", 160.21766208),
            ("stress.unit", volume_series(), "GPa", "total", 1.),
            ("energy.normalization", volume_series(per_atom=True, natoms=32), "eV/Angstrom^3", "total", 32.),
            ("energy.normalization", volume_series(natoms=32), "eV/Angstrom^3", "per_atom", 1/32),
        ]
        for field_name, data, stress_unit, normalization, slope in examples:
            with self.subTest(field=field_name, declared=(stress_unit, normalization)):
                # The exact quadratic E(V) and its pressure derivative carry
                # the evidence even without a reference interval or inline units.
                data = no_header_units(data).replace("energy_normalization=total ", "")
                self.source.write_text(data.replace('energy_per_atom_range_eV="-2.1 -1.7" ', ""))
                self.declare(stress_unit=stress_unit, normalization=normalization)
                entry, = self.run_audit(self.source, 2, "--declaration", self.declaration)["files"]
                self.assertEqual(entry["status"], "unresolved")
                verdict = entry["field_verdicts"][field_name]
                self.assertEqual(verdict["status"], "contradicted", verdict)
                self.assertIsNotNone(verdict["declared"])
                self.assertTrue(verdict["measured"])
                group, = entry["groups"]
                self.assertAlmostEqual(group["slope_trace_over_dEdV"], slope)
                if field_name == "energy.normalization":
                    self.assertAlmostEqual(group["alternate_normalization_slope"], 1.)

    def test_declaration_rejects_different_source_bytes(self):
        self.source.write_text(volume_series())
        self.declare()
        # A harmless trailing newline preserves every value and changes the SHA-256.
        with self.source.open("a") as stream:
            stream.write("\n")
        code = audit_labels.main([str(self.source), "--json", str(self.output),
                                  "--declaration", str(self.declaration)])
        self.assertEqual(code, 1)

    def test_nine_entry_tensor_and_repeated_atom_markers(self):
        data = no_header_units(volume_series(natoms=32)).replace('energy_per_atom_range_eV="-2.1 -1.7" ', "")
        lines = []
        for line in data.splitlines():
            if line.startswith("Lattice="):
                line = line.split(' stress_voigt="', 1)[0]
                line = line.replace("energy_normalization=total ", "")
                line = line.replace("id:I:1:force_id:I:1", "magmoms:R:1")
            elif line.startswith("Li "):
                line = line.rsplit(" ", 2)[0] + " 0.0"
            lines.append(line)
        self.source.write_text("\n".join(lines) + "\n")
        self.declare()
        entry, = self.run_audit(self.source, 0, "--declaration", self.declaration)["files"]
        verdicts = entry["field_verdicts"]
        for name in ("force.unit", "stress.layout", "stress.shear_factor"):
            self.assertEqual(verdicts[name]["status"], "declaration_only")
        for name in ("energy.unit", "energy.normalization", "stress.unit", "stress.sign", "cell.handedness"):
            self.assertEqual(verdicts[name]["status"], "resolved")
        self.assertEqual(verdicts["force.atom_order"]["status"], "unverifiable")
        self.assertIsNone(entry["conversion"]["forces"]["atom_order"])
        self.assertAlmostEqual(entry["groups"][0]["slope_trace_over_dEdV"], 1.)
        self.assertAlmostEqual(entry["groups"][0]["correlation"], 1.)

        self.declare(shear=2)
        doubled, = self.run_audit(self.source, 0, "--declaration", self.declaration)["files"]
        shear = doubled["field_verdicts"]["stress.shear_factor"]
        self.assertEqual((shear["status"], shear["declared"]), ("declaration_only", 2))
        self.declare(layout=False)
        undeclared, = self.run_audit(self.source, 2, "--declaration", self.declaration)["files"]
        self.assertEqual(undeclared["field_verdicts"]["stress.layout"]["status"], "undeclared")

    def test_volume_vote_thresholds_and_abstention(self):
        # Only Li passes all three thresholds simultaneously. Each other
        # composition has the opposite sign and fails exactly one criterion.
        gate = LABEL_GATE_MIN_ABS_CORRELATION
        self.assertEqual(audit_labels.MIN_ABS_CORRELATION, gate)
        cases = [
            ("Li", 30, .501, gate + .001, 1.),
            ("Na", 29, 16., 1., -1.),
            ("K", 32, .499, 1., -1.),
            ("Mg", 32, 16., gate - .001, -1.),
        ]
        data = "".join(volume_series(species=symbol, stress_scale=scale, count=n, span=span,
                                     correlation=corr) for symbol, n, span, corr, scale in cases)
        self.source.write_text(no_header_units(data))
        self.declare()
        entry, = self.run_audit(self.source, 0, "--declaration", self.declaration)["files"]
        groups = {next(iter(g["composition"])): g for g in entry["groups"]}
        self.assertEqual(set(groups), {row[0] for row in cases})
        for symbol, count, span, corr, scale in cases:
            with self.subTest(species=symbol):
                group = groups[symbol]
                self.assertEqual(group["frames_used"], count)
                self.assertAlmostEqual(group["volume_max_A3"]-group["volume_min_A3"], span)
                self.assertAlmostEqual(group["correlation"], corr*scale)
                if symbol == "Li":
                    self.assertTrue(group["eligible"])
                    self.assertEqual(group["vote"], "agree")
                else:
                    self.assertFalse(group["eligible"])
                    self.assertEqual(group["status"], "insufficient")
                    self.assertEqual(group["vote"], "abstain")
        for field_name in ("stress.unit", "stress.sign"):
            self.assertEqual(entry["field_verdicts"][field_name]["status"], "resolved")

    def test_unit_discriminator_separates_scales_from_eos_slope_agreement(self):
        scales = [(1., "eV/A^3"), (audit_labels.GPA, "GPa"), (10 * audit_labels.GPA, "kBar")]
        for (lower, low_unit), (upper, high_unit) in zip(scales, scales[1:]):
            midpoint = math.sqrt(lower * upper)
            for sign in (-1, 1):
                with self.subTest(midpoint=midpoint, sign=sign):
                    self.assertIsNone(audit_labels.unit_discriminator(sign * midpoint))
                    self.assertEqual(audit_labels.unit_discriminator(sign * midpoint * .999), low_unit)
                    self.assertEqual(audit_labels.unit_discriminator(sign * midpoint * 1.001), high_unit)
        self.assertIsNone(audit_labels.unit_discriminator(.999 / math.sqrt(audit_labels.GPA)))
        self.assertIsNone(audit_labels.unit_discriminator(1.001 * scales[-1][0] * math.sqrt(10)))
        # Half the analytic derivative always has the correct sign and scale
        # class, with a known 50% discrepancy in the physical slope.
        self.source.write_text(volume_series(stress_scale=.5, natoms=32))
        self.declare()
        entry, = self.run_audit(self.source, 0, "--declaration", self.declaration)["files"]
        group, = entry["groups"]
        self.assertEqual(group["unit"], "eV/A^3")
        self.assertEqual(entry["field_verdicts"]["stress.unit"]["status"], "resolved")
        fit = group["eos_consistency"]
        self.assertAlmostEqual(fit["slope_over_expected"], .5)
        self.assertAlmostEqual(fit["relative_deviation"], -.5)
        self.assertTrue(fit["estimator_limit"])

    def test_dataset_own_li_range_cannot_resolve_energy_unit_without_a_voting_eos(self):
        # Give the Li fixture its own exact E/N bounds. All values pass by
        # construction and the group has too few frames for an EOS vote.
        data = volume_series(count=8).replace('energy_per_atom_range_source="analytic fixture energy scale" ', "")
        raw = [float(audit_labels.header_fields(line)["energy"]) for line in data.splitlines()
               if line.startswith("Lattice=")]
        low, high = min(raw) / 2, max(raw) / 2
        self.source.write_text(data.replace('"-2.1 -1.7"', f'"{low} {high}"'))
        self.declare()
        entry, = self.run_audit(self.source, 2, "--declaration", self.declaration)["files"]
        observed = entry["summary"]["raw_energy_divided_by_n"]
        self.assertEqual((observed["min"], observed["max"]), (low, high))
        self.assertEqual(entry["field_verdicts"]["energy.unit"]["status"], "insufficient")
        self.assertEqual(entry["groups"][0]["vote"], "abstain")

    def test_two_atom_curvatures_in_same_band_cannot_resolve_normalization(self):
        self.source.write_text(volume_series().replace('energy_per_atom_range_eV="-2.1 -1.7" ', ""))
        self.declare()
        entry, = self.run_audit(self.source, 2, "--declaration", self.declaration)["files"]
        self.assertEqual(entry["field_verdicts"]["energy.normalization"]["status"], "insufficient")
        self.assertAlmostEqual(entry["groups"][0]["alternate_normalization_slope"], .5)

    def test_directory_manifest_supplies_split_units(self):
        split = self.work / "split"
        split.mkdir()
        pieces, members = [], {}
        for i, (name, symbol) in enumerate((("train", "Li"), ("valid", "Na"), ("test", "K"))):
            part = no_header_units(volume_series(species=symbol))
            pieces.append(part)
            (split / f"{name}.extxyz").write_text(part)
            members[name] = {"count": 32, "indices": list(range(i*32, (i+1)*32))}
        self.source.write_text("".join(pieces))
        # This is the existing split-manifest schema. Its SHA identifies the
        # original source. indices identify the bytes in each split member.
        manifest = {
            "source": str(self.source), "source_sha256": digest(self.source), "splits": members,
            "units": {"energy": "eV", "positions": "Angstrom", "forces": "eV/Angstrom",
                      "stress": "ASE extxyz stress units; expected eV/Angstrom^3"},
        }
        (split / "dataset_manifest.json").write_text(json.dumps(manifest))
        report = self.run_audit(split, 0)
        self.assertEqual({Path(e["path"]).stem for e in report["files"]}, set(members))
        for entry in report["files"]:
            with self.subTest(member=entry["path"]):
                self.assertEqual(entry["status"], "declaration_only")
                self.assertEqual(entry["field_verdicts"]["force.unit"]["status"], "declaration_only")
                for field_name in ("stress.unit", "energy.unit"):
                    self.assertEqual(entry["field_verdicts"][field_name]["status"], "resolved")
                self.assertEqual(entry["conversion"]["forces"]["unit"], "eV/A")
                self.assertEqual(entry["conversion"]["stress"]["unit"], "eV/A^3")
                self.assertEqual(entry["conversion"]["energy"]["unit"], "eV")
        member = split / "valid.extxyz"
        member.write_text(member.read_text().replace("0.1 0 0", "0.2 0 0", 1))
        self.run_audit(split, 1)

    def test_conflicting_shear_and_order_evidence(self):
        self.source.write_text(volume_series(shear_factor=2))
        doubled, = self.run_audit(self.source, 0)["files"]
        self.assertEqual(doubled["field_verdicts"]["stress.shear_factor"]["status"], "resolved")
        self.assertEqual(doubled["conversion"]["stress"]["shear_factor"], 2)
        data = volume_series()
        for field_name, bad in [
            ("stress.shear_factor", data.replace("stress_shear_factor=1", "stress_shear_factor=2")),
            ("stress.layout", data.replace("xx yy zz yz xz xy", "xx yy zz xy xz yz")),
            ("force.atom_order", data.replace("0 11 11\n", "0 11 13\n")),
        ]:
            with self.subTest(field=field_name):
                self.source.write_text(bad)
                entry, = self.run_audit(self.source, 2)["files"]
                self.assertEqual(entry["field_verdicts"][field_name]["status"], "contradicted")

    def test_missing_units_keep_conditional_fit_and_bad_forces_visible(self):
        data = volume_series().replace("energy_unit=eV ", "").replace("force_unit=eV/A ", "")
        self.source.write_text(data.replace("0.1 0 0 11", "nan inf 0 11"))
        entry, = self.run_audit(self.source, 2)["files"]
        group, = entry["groups"]
        self.assertAlmostEqual(group["slope_trace_over_dEdV"], 1.)
        self.assertEqual(group["status"], "unresolved")
        self.assertIsNone(entry["conversion"]["energy"]["unit"])
        energy_unit = entry["field_verdicts"]["energy.unit"]
        self.assertEqual(energy_unit["status"], "undeclared")
        self.assertIsNone(energy_unit["declared"])
        self.assertNotIn("frames", entry)
        self.assertEqual(set(self.work.iterdir()), {self.source, self.output, self.output.with_suffix(".md")})
        details = self.work / "frame-records.json"
        with_details, = self.run_audit(self.source, 2, "--frames-out", details)["files"]
        self.assertEqual(entry, with_details)
        detail, = json.loads(details.read_bytes())["files"]
        self.assertEqual((detail["path"], detail["sha256"]), (entry["path"], digest(self.source)))
        self.assertEqual([frame["index"] for frame in detail["frames"]], list(range(entry["summary"]["complete_frames"])))
        for label, count in entry["summary"]["label_counts"].items():
            self.assertEqual(count, sum(frame["has_" + label] for frame in detail["frames"]))
        components = detail["frames"][0]["forces"]["components"]
        self.assertEqual((components["nan"], components["inf"]), (1, 1))
        details.write_text("previous detailed run")
        self.run_audit(self.source, 2)
        self.assertEqual(details.read_text(), "previous detailed run")
        for reserved in (self.source, self.output, self.output.with_suffix(".md")):
            with self.subTest(reserved=reserved):
                before = digest(reserved)
                self.assertEqual(audit_labels.main([str(self.source), "--json", str(self.output),
                                                    "--frames-out", str(reserved)]), 1)
                self.assertEqual(digest(reserved), before)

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
        for item in short["files"]:
            self.assertEqual(item["field_verdicts"]["stress.sign"]["status"], "insufficient")
            self.assertEqual(item["field_verdicts"]["stress.unit"]["status"], "insufficient")
        (split / "test.extxyz").write_text(frame + "2\n")
        bad = self.run_audit(split, 1)
        self.assertIn("error", [item["status"] for item in bad["files"]])
