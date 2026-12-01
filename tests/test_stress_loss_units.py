import unittest
import torch
from train_apuf import GPA_PER_EV_A3, stress_residual_for_loss, build_arg_parser


class StressLossUnitTests(unittest.TestCase):
    def test_gpa_residual_is_exact_unit_conversion(self):
        pred=torch.tensor([[0.001, -0.002, 0.003]],dtype=torch.float64)
        target=torch.tensor([[0.0005, -0.001, 0.002]],dtype=torch.float64)
        eV=stress_residual_for_loss(pred,target,"eV_A3")
        GPa=stress_residual_for_loss(pred,target,"GPa")
        self.assertTrue(torch.allclose(GPa,eV*GPA_PER_EV_A3,rtol=1e-14,atol=1e-14))

    def test_mse_weight_equivalence(self):
        pred=torch.tensor([0.002,-0.001],dtype=torch.float64)
        target=torch.tensor([0.001,0.0005],dtype=torch.float64)
        mse_eV=stress_residual_for_loss(pred,target,"eV_A3").square().mean()
        mse_GPa=stress_residual_for_loss(pred,target,"GPa").square().mean()
        self.assertAlmostEqual(float(mse_GPa/mse_eV),GPA_PER_EV_A3**2,places=7)

    def test_common_stress_coefficient_matches_gpa_recipe(self):
        common_weight=0.1
        equivalent_eV_A3_weight=common_weight*GPA_PER_EV_A3**2
        self.assertAlmostEqual(equivalent_eV_A3_weight,2566.97,places=1)

    def test_training_defaults_match_common_stress_profile(self):
        args=build_arg_parser().parse_args(["--train","train.xyz","--valid","valid.xyz","--test","test.xyz"])
        self.assertEqual(args.lambda_energy,1.0)
        self.assertEqual(args.lambda_force,1.0)
        self.assertEqual(args.lambda_stress,0.1)
        self.assertEqual(args.stress_loss_unit,"GPa")
        self.assertIsNone(args.stress_per_batch)  # main resolves this to batch_size

    def test_unknown_unit_rejected(self):
        with self.assertRaises(ValueError):
            stress_residual_for_loss(torch.ones(1),torch.zeros(1),"bar")


if __name__=="__main__":
    unittest.main(verbosity=2)
