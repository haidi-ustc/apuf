import unittest
import numpy as np
import torch
from src.apuf_invariant import APUFInvariant
from train_apuf import fit_elemental_reference


class FakeAtoms:
    def __init__(self,numbers,energy):
        self.numbers=np.asarray(numbers,dtype=np.int64)
        self.energy=float(energy)
    def get_potential_energy(self):
        return self.energy


class ElementalBaselineTests(unittest.TestCase):
    def test_least_squares_fits_composition_energy(self):
        # E = 2*mu_Li + 1*mu_O; use several compositions to identify both.
        frames=[
            FakeAtoms([3,3],-2.0),
            FakeAtoms([3,8],-3.0),
            FakeAtoms([8,8],-4.0),
            FakeAtoms([3,3,8],-4.0),
        ]
        model=APUFInvariant(max_z=118,hidden=16,rank=4,radial_channels=2)
        baseline=fit_elemental_reference(model,frames,torch.device("cpu"))
        self.assertAlmostEqual(baseline["3"],-1.0,places=5)
        self.assertAlmostEqual(baseline["8"],-2.0,places=5)

    def test_unseen_species_reference_remains_zero(self):
        frames=[FakeAtoms([3,3],-2.0),FakeAtoms([3,3],-3.2)]
        model=APUFInvariant(max_z=118,hidden=16,rank=4,radial_channels=2)
        fit_elemental_reference(model,frames,torch.device("cpu"))
        self.assertEqual(float(model.atomic_energy[8]),0.0)


if __name__=="__main__":
    unittest.main(verbosity=2)
