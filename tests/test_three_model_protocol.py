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


if __name__=="__main__":
    unittest.main(verbosity=2)
