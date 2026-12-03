"""Stage v0.7.3 I3.1: train-only constant baseline denominators on named splits only."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools import constant_baseline as cb

GPA = 160.21766208


def frame(energy, forces, stress):
    head = ('2\nProperties=species:S:1:pos:R:3:forces:R:3 energy={} Lattice="5 0 0 0 5 0 0 0 5" '
            'stress="{}"\n').format(energy, " ".join(str(x) for x in stress))
    return head + "".join(f"Li {1.5 * i} 0 0 {f[0]} {f[1]} {f[2]}\n" for i, f in enumerate(forces))


class ConstantBaselineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        zero = [[0, 0, 0], [0, 0, 0]]
        flat = [0] * 9
        # Train: E/N = -1 and -3, so c = -2 eV/atom.
        (self.dir / "train.extxyz").write_text(frame(-2.0, zero, flat) + frame(-6.0, [[2, 0, 0], [0, 0, 0]], flat))
        (self.dir / "valid.extxyz").write_text(
            frame(-5.0, [[1, 0, 0], [-1, 0, 2]], [0.1, 0, 0, 0, 0.2, 0, 0, 0, 0.3]))
        # A test file that cannot be parsed: reading it would fail the run.
        (self.dir / "test.extxyz").write_text("this is not extxyz\n")

    def run_tool(self, *splits):
        out = self.dir / "denom.json"
        argv = ["--split-dir", str(self.dir), "--json", str(out)]
        for s in splits:
            argv += ["--split", s]
        with contextlib.redirect_stdout(io.StringIO()):
            cb.main(argv)
        return json.loads(out.read_text())

    def test_denominators_from_train_constant(self):
        """Catches: a constant fitted off train, or the wrong reductions.
        Carrying assertion: hand-computed valid denominators."""
        report = self.run_tool("valid")
        self.assertAlmostEqual(report["constant_eV_per_atom"], -2.0)
        valid = report["splits"]["valid"]
        self.assertAlmostEqual(valid["energy"]["value"], 0.5)          # |-2.5 - (-2)|
        self.assertEqual(valid["energy"]["unit"], "eV/atom")
        self.assertAlmostEqual(valid["force"]["value"], 4 / 6)          # mean |F component|
        self.assertEqual(valid["force"]["count"], 6)
        self.assertAlmostEqual(valid["stress"]["value"], 0.6 / 9)       # nine entries
        self.assertEqual(valid["stress"]["count"], 9)
        self.assertAlmostEqual(valid["stress_GPa"]["value"], 0.6 / 9 * GPA)
        self.assertNotIn("train", report["splits"])                     # fitted, not reported

    def test_never_opens_an_unnamed_split(self):
        """Catches: a tool that touches test (or any unnamed split).
        Carrying assertion: the unparsable test file is never read unless named."""
        report = self.run_tool("valid", "train")
        self.assertEqual(report["opened_splits"], ["train", "valid"])
        self.assertNotIn("test", report["files"])
        self.assertAlmostEqual(report["splits"]["train"]["force"]["value"], 2 / 12)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool("test")                                       # named: it is read and fails

    def test_manifest_digest_mismatch_is_refused(self):
        (self.dir / "manifest.json").write_text(json.dumps({"artifact_sha256": {"valid.extxyz": "0" * 64}}))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool("valid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
