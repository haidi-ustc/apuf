"""Stage s24 I3: calibration factors, calibrated stress weights and the harness flag
(pure standard library: synthetic term tables, no framework imports)."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import criterion_conformance as cc
from tools import reference_loss as ref

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_three_models_cal", ROOT / "benchmarks" / "compare_three_models.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

REFERENCE = [{"energy": 1e-3 * (k + 1), "force": 2e-2 * (k + 2), "stress": 3.0 * (k + 1)} for k in range(5)]


def part(frameworks, digest="p0"):
    return {"panel_sha256": digest, "reference": {"batches": REFERENCE}, "frameworks": frameworks}


def scaled(e=1.0, f=1.0, s=1.0, f_vary=False):
    return {"batches": [{"energy": r["energy"] * e,
                         "force": r["force"] * f * ((1.0 + 0.05 * k) if f_vary else 1.0),
                         "stress": r["stress"] * s} for k, r in enumerate(REFERENCE)]}


class CalibrationTests(unittest.TestCase):
    def merged(self):
        return cc.merge([part({"apuf": scaled(), "mattersim": scaled(f_vary=True)}),
                         part({"chgnet": scaled(s=0.5), "other": {"unavailable": "missing chgnet"}})],
                        reference_lambda_stress=(0.1, 2e-4))

    def test_factors_status_and_calibrated_weights(self):
        """Carrying assertions: a constant ratio is steerable (weight = λ/ratio); a ratio that
        varies with the batch marks the framework 'partially matched, factor varies with batch'."""
        out = self.merged()
        apuf, ms, ch = (out["frameworks"][k] for k in ("apuf", "mattersim", "chgnet"))
        self.assertEqual(apuf["status"], "matched")
        self.assertEqual(apuf["calibrated_stress_weight"], {"0.1": 0.1, "0.0002": 2e-4})
        self.assertEqual(ms["status"], "partially matched, factor varies with batch")
        self.assertEqual(ms["terms_varying_with_batch"], ["force"])
        self.assertIsNone(ms["calibrated_force_weight"])
        self.assertAlmostEqual(ms["stress_factor"], 1.0, places=15)
        self.assertAlmostEqual(ch["calibrated_stress_weight"]["0.0002"], 4e-4, places=18)
        self.assertEqual(ch["nominal_to_calibrated"], "nominal 0.1 → calibrated 0.2")
        self.assertEqual(out["frameworks"]["other"]["status"], "unavailable")
        self.assertAlmostEqual(cc.stress_weight_for(out, "chgnet", 6e-4), 1.2e-3, places=18)

    def test_refuses_mixed_panels_and_unsteerable_stress(self):
        with self.assertRaises(ValueError):
            cc.merge([part({"apuf": scaled()}, "p0"), part({"chgnet": scaled()}, "p1")])
        bad = {"batches": [dict(r, stress=r["stress"] * (1 + k)) for k, r in enumerate(REFERENCE)]}
        out = cc.merge([part({"x": bad})])
        self.assertIsNone(out["frameworks"]["x"]["calibrated_stress_weight"])
        with self.assertRaises(ValueError):
            cc.stress_weight_for(out, "x", 0.1)

    def test_reference_rows_from_real_terms(self):
        """The reference side of `terms` is reference_loss.terms on the panel frames."""
        frames = ref.conformance_batches(1)[0][1]
        panel = {"batches": [{"frame_indices": list(range(8)), "frames": frames}]}
        with patch.object(cc, "available", return_value=(False, "missing torch")):
            out = cc.panel_terms(panel, ["apuf"])
        self.assertEqual(out["reference"]["batches"][0]["force"], ref.terms(frames)["force"])
        self.assertEqual(out["frameworks"]["apuf"], {"unavailable": "missing torch"})

    def test_harness_applies_calibrated_weights(self):
        """Carrying assertion: --stress-weight-calibrated sets each model's own stress weight
        to λ_ref / factor, records the status, and trains each model in its own script."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("train", "valid", "test"):
                (d / f"{name}.extxyz").write_text("")
            cal = d / "calibration.json"
            cal.write_text(json.dumps(self.merged()))
            a = harness.build_parser().parse_args(
                ["--train", str(d / "train.extxyz"), "--valid", str(d / "valid.extxyz"),
                 "--test", str(d / "test.extxyz"), "--common-stress-weight", "2e-4",
                 "--stress-weight-calibrated", str(cal)])
            records = harness.objective_calibration(a)
            t = d / "test.extxyz"
            value = lambda cmd, flag: cmd[cmd.index(flag) + 1]  # noqa: E731
            self.assertEqual(float(value(harness.apuf_command(a, "tr", "va", t, "c.pt"), "--lambda-stress")), 2e-4)
            self.assertEqual(float(value(harness.mattersim_command(a, "tr", "va", t, "m.json"),
                                         "--stress-loss-ratio")), 2e-4)
            self.assertEqual(float(value(harness.chgnet_command(a, "tr", "va", t, "c.json"),
                                         "--stress-loss-ratio")), 4e-4)
            self.assertEqual(records["mattersim"]["status"],
                             "objective: partially matched, factor varies with batch")
            self.assertEqual(records["chgnet"]["calibrated_stress_weight"], 4e-4)
            self.assertIn("--save-checkpoint", harness.mattersim_command(a, "tr", "va", t, d / "m.json"))
            # Full run with the trainers mocked: the report carries the calibration record.
            fake = {"parameters": 1, "training_wall_seconds": 1.0, "test_metrics": {}, "test": {}}
            with patch.object(harness, "run_command", return_value=1.0), \
                    patch.object(harness, "read_json", side_effect=lambda p: (
                        json.loads(Path(p).read_text()) if str(p).endswith("calibration.json") else fake)), \
                    redirect_stdout(io.StringIO()):
                report = harness.main(["--train", str(d / "train.extxyz"), "--valid", str(d / "valid.extxyz"),
                                       "--test", str(t), "--common-stress-weight", "2e-4",
                                       "--stress-weight-calibrated", str(cal), "--out-dir", str(d / "run")])
            per_model = report["objective_calibration"]["per_model"]
            self.assertEqual(set(per_model), {"apuf", "mattersim", "chgnet"})
            self.assertEqual(report["rows"][2]["details"]["objective"]["calibrated_stress_weight"], 4e-4)
            self.assertIn("provenance", report)

    def test_without_calibration_weights_are_nominal(self):
        with tempfile.TemporaryDirectory() as d:
            a = harness.build_parser().parse_args(["--train", "t", "--valid", "v", "--common-stress-weight", "0.1"])
            records = harness.objective_calibration(a)
            self.assertEqual(records["chgnet"]["status"], "nominal weights, objective not calibrated")
            self.assertEqual(harness.chgnet_command(a, "tr", "va", "te", Path(d) / "c.json")[
                harness.chgnet_command(a, "tr", "va", "te", Path(d) / "c.json").index("--stress-loss-ratio") + 1],
                "0.1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
