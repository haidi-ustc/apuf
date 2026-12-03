"""Stage s24 I3: each framework's own criterion vs tools/reference_loss.py in prediction space.

Value and dL/d(prediction) in float64 on deliberately unequal fixtures (N ∈ {2, 8, 32},
residuals 1e-4 … 1e1, zero / one / all stress labels, stress_per_batch < B, a partial
final batch). APUF needs torch; MatterSim and CHGNet are skipped where not installed
and run in their own environments on the GPU host. The expectations below for MatterSim
1.2.0 and CHGNet 0.4.2 were read from their source (Potential.loss_calc, CombinedLoss):
energy per atom and stress (GPa, nine entries) are the reference terms; forces are an MSE
pooled over all atoms of the batch, which equals the reference only when every frame has
the same N. A test fails if a pinned version stops behaving as recorded.
"""
import importlib.util
import json
import math
import unittest

from tools import criterion_conformance as cc
from tools import reference_loss as ref


def have(*modules):
    return all(importlib.util.find_spec(m) is not None for m in modules)


class ReferenceSelfConsistency(unittest.TestCase):
    def test_within_and_deviation_helpers(self):
        self.assertTrue(cc.within([1.0, 2.0], [1.0, 2.0 + 1e-13]))
        self.assertFalse(cc.within([1.0], [1.0 + 1e-6]))
        self.assertFalse(cc.within([float("nan")], [1.0]))
        a, r = ref.max_deviation({"x": [1.0, 3.0]}, {"x": [1.0, 2.0]})
        self.assertEqual((a, r), (1.0, 0.5))


@unittest.skipUnless(have("torch", "numpy"), "APUF conformance needs torch")
class ApufConformance(unittest.TestCase):
    def test_apuf_criterion_is_the_reference(self):
        """Carrying assertion: value and derivative within rtol 1e-10 / atol 1e-12 on every fixture,
        including zero/one stress labels and stress_per_batch < B (APUF expresses all of them)."""
        for lam in ((1.0, 1.0, 0.1), (1.0, 1.0, 2e-4), (1.0, 2.0, 6e-4)):
            report = cc.conform("apuf", lam)
            self.assertEqual(report["not_expressible"], [])
            self.assertTrue(report["conforms_on_all_expressible"], json.dumps(report, indent=1)[:3000])
            self.assertLessEqual(report["max_gradient_rel"], 1e-10)


def _term(report, fixture, term):
    return report["fixtures"][fixture]["terms"][term]["within_tolerance"]


@unittest.skipUnless(have("torch", "mattersim"), "mattersim not installed in this environment")
class MatterSimConformance(unittest.TestCase):
    def test_recorded_behaviour_of_loss_calc(self):
        r = cc.conform("mattersim", (1.0, 1.0, 0.1))
        self.assertEqual(r["not_expressible"],
                         sorted(["one_stress_label", "zero_stress_labels", "stress_per_batch_2_of_8"]))
        for fixture in ("all_stress_unequal_N", "partial_final_batch_3", "equal_N_all_stress"):
            self.assertTrue(_term(r, fixture, "energy"), fixture)
            self.assertTrue(_term(r, fixture, "stress"), fixture)
        self.assertTrue(r["fixtures"]["equal_N_all_stress"]["conforms"])
        self.assertFalse(_term(r, "all_stress_unequal_N", "force"))      # pooled over atoms


@unittest.skipUnless(have("torch", "chgnet"), "chgnet not installed in this environment")
class ChgnetConformance(unittest.TestCase):
    def test_recorded_behaviour_of_combined_loss(self):
        r = cc.conform("chgnet", (1.0, 1.0, 0.1))
        self.assertEqual(r["not_expressible"], ["stress_per_batch_2_of_8"])
        for fixture in ("all_stress_unequal_N", "one_stress_label", "partial_final_batch_3", "equal_N_all_stress"):
            self.assertTrue(_term(r, fixture, "energy"), fixture)
            self.assertTrue(_term(r, fixture, "stress"), fixture)
        self.assertTrue(r["fixtures"]["equal_N_all_stress"]["conforms"])
        self.assertFalse(_term(r, "all_stress_unequal_N", "force"))      # pooled over atoms
        zero = r["fixtures"]["zero_stress_labels"]
        self.assertTrue(math.isnan(zero["terms"]["stress"]["framework"]))  # MSE of an empty set


if __name__ == "__main__":
    unittest.main(verbosity=2)
