import importlib.util
import unittest
from pathlib import Path

SCRIPT=Path(__file__).resolve().parents[1]/"benchmarks"/"compare_three_models.py"
spec=importlib.util.spec_from_file_location("compare_three_models",SCRIPT)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ThreeModelProtocolTests(unittest.TestCase):
    def test_stress_gpa_is_derived_from_eva3(self):
        row=module.normalize_row("APUF",100,12.0,{
            "energy_mae_eV_atom":0.01,
            "force_mae_eV_A":0.02,
            "stress_mae_eV_A3":0.001,
        },{})
        self.assertAlmostEqual(row["stress_mae_GPa"],0.001*module.GPA,places=12)

    def test_explicit_gpa_metric_is_preserved(self):
        row=module.normalize_row("CHGNet",100,12.0,{
            "stress_mae_eV_A3":0.001,
            "stress_mae_GPa":0.16,
        },{})
        self.assertEqual(row["stress_mae_GPa"],0.16)

    def test_missing_stress_remains_none(self):
        row=module.normalize_row("model",None,None,{}, {})
        self.assertIsNone(row["stress_mae_GPa"])
        self.assertIsNone(row["stress_mae_eV_A3"])


class HarnessPassThroughTests(unittest.TestCase):
    """Stage v0.7.3 I6: one stress weight and the APUF architecture flags reach the runs."""

    def setUp(self):
        import tempfile
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for name in ("train","valid","test"):
            (self.root/f"{name}.extxyz").write_text("")

    def args(self,*extra):
        return module.build_parser().parse_args(
            ["--train",str(self.root/"train.extxyz"),"--valid",str(self.root/"valid.extxyz"),*extra])

    @staticmethod
    def value(cmd,flag):
        return cmd[cmd.index(flag)+1]

    def test_common_stress_weight_reaches_all_three(self):
        a=self.args("--test",str(self.root/"test.extxyz"),"--common-stress-weight","0.03")
        t=self.root/"test.extxyz"
        self.assertEqual(self.value(module.apuf_command(a,"tr","va",t,"c.pt"),"--lambda-stress"),"0.03")
        self.assertEqual(self.value(module.mattersim_command(a,"tr","va",t,"m.json"),"--stress-loss-ratio"),"0.03")
        self.assertEqual(self.value(module.chgnet_command(a,"tr","va",t,"c.json"),"--stress-loss-ratio"),"0.03")

    def test_apuf_command_parses_in_the_trainer(self):
        """Catches: architecture flags accepted by the harness but not forwarded.
        Carrying assertion: train_apuf's own parser sees the requested values."""
        import train_apuf
        a=self.args("--apuf-radial-channels","8","--apuf-angular-species-rank","8","--apuf-cutoff","6.0",
                    "--common-stress-weight","0.03","--apuf-grad-clip","3.0")
        cmd=module.apuf_command(a,"tr","va",None,"c.pt")
        parsed=train_apuf.build_arg_parser().parse_args(cmd[1:])
        self.assertEqual((parsed.radial_channels,parsed.angular_species_rank,parsed.cutoff),(8,8,6.0))
        self.assertEqual((parsed.lambda_stress,parsed.grad_clip,parsed.stress_per_batch),(0.03,3.0,8))
        self.assertIsNone(parsed.test)
        self.assertNotIn("--test",cmd)

    def test_harness_defaults_equal_trainer_defaults(self):
        """The published rows were run without these flags; forwarding defaults changes nothing."""
        import train_apuf
        trainer=train_apuf.build_arg_parser().parse_args([])
        parsed=train_apuf.build_arg_parser().parse_args(
            module.apuf_command(self.args(),"tr","va",None,"c.pt")[1:])
        for key in ("radial_channels","angular_species_rank","cutoff","hidden","rank"):
            self.assertEqual(getattr(parsed,key),getattr(trainer,key),key)

    def test_run_json_records_forwarded_commands_and_seals_test(self):
        import io, json
        from contextlib import redirect_stdout
        from unittest.mock import patch
        out=self.root/"run"
        fake={"parameters":88357,"training_wall_seconds":1.0,"test_metrics":None}
        with patch.object(module,"run_command",return_value=1.0) as run, \
                patch.object(module,"read_json",return_value=fake), redirect_stdout(io.StringIO()):
            module.main(["--train",str(self.root/"train.extxyz"),"--valid",str(self.root/"valid.extxyz"),
                         "--skip-mattersim","--skip-chgnet","--apuf-radial-channels","8",
                         "--out-dir",str(out)])
        report=json.loads((out/"three_model_comparison.json").read_text())
        cmd=report["commands"]["APUF-Invariant"]
        self.assertEqual(cmd[1:],[str(x) for x in run.call_args[0][2]])
        self.assertEqual(cmd[cmd.index("--radial-channels")+1],"8")
        self.assertNotIn("--test",cmd)
        self.assertTrue(report["test_sealed"])
        self.assertEqual(report["harness_args"]["apuf_radial_channels"],8)
        self.assertEqual(report["rows"][0]["details"]["architecture"]["radial_channels"],8)

    def test_comparators_need_a_test_file(self):
        import io
        from contextlib import redirect_stderr
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            module.main(["--train",str(self.root/"train.extxyz"),"--valid",str(self.root/"valid.extxyz"),
                         "--out-dir",str(self.root/"x")])


if __name__=="__main__":
    unittest.main(verbosity=2)
