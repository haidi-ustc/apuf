"""radial_scalars (opt-in v0.6.6, default since v0.6.7): flag-on physics checks
and flag-off (--no-radial-scalars) regression against frozen v0.6.5."""
import importlib.util
import math
import unittest
from pathlib import Path

import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress, model_from_config

_REF_PATH = Path(__file__).resolve().parent/"apuf_v065_reference.py"


def _load_v065():
    spec = importlib.util.spec_from_file_location("apuf_v065_reference", _REF_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONFIG = dict(max_z=118, hidden=24, rank=4, radial_channels=3, cutoff=3.8, image_range=1)
SHIFTS = torch.tensor([[i, j, k] for i in range(-1, 2) for j in range(-1, 2)
                       for k in range(-1, 2)], dtype=torch.float64)
PBC = (True, True, True)


class RadialScalarsOnTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.model = APUFInvariant(**CONFIG, radial_scalars=True).double()
        # Make the new input columns clearly non-negligible in the energy.
        with torch.no_grad():
            self.model.radial_readout[0].weight[:, -CONFIG["radial_channels"]:].normal_(std=0.5)
        self.z = torch.tensor([3, 3, 8, 1], dtype=torch.long)
        self.pos = torch.tensor([[0.1, 0.2, 0.3], [1.6, 0.3, 0.4],
                                 [0.4, 1.7, 0.5], [2.0, 2.0, 1.1]], dtype=torch.float64)
        self.cell = torch.tensor([[6.0, 0.0, 0.0], [-0.3, 5.9, 0.0], [0.2, 0.1, 6.1]],
                                 dtype=torch.float64)
        self.volume = float(torch.linalg.det(self.cell).abs())

    def _e(self, z, pos, cell, strain=None):
        return self.model(z, pos, cell, strain=strain, image_shifts=SHIFTS)

    def test_readout_width_and_density_path_is_live(self):
        k = CONFIG["radial_channels"]
        expected=CONFIG["hidden"]+CONFIG["rank"]+k+CONFIG["radial_channels"]*CONFIG["rank"]
        self.assertEqual(self.model.radial_readout[0].in_features, expected)
        energy = self._e(self.z, self.pos, self.cell)
        grad = torch.autograd.grad(energy, self.model.radial_readout[0].weight)[0]
        density_start=CONFIG["hidden"]+CONFIG["rank"]
        self.assertGreater(float(grad[:, density_start:density_start+k].abs().sum()), 0.0)
        self.assertGreater(float(grad[:, density_start+k:].abs().sum()), 0.0)

    def test_rotation_invariance(self):
        t = 0.57; c = math.cos(t); s = math.sin(t)
        q = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=torch.float64)
        e1 = self._e(self.z, self.pos, self.cell)
        e2 = self._e(self.z, self.pos@q.T, self.cell@q.T)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-9, rtol=1e-9))

    def test_translation_invariance(self):
        shift = torch.tensor([1.7, -0.8, 2.2], dtype=torch.float64)
        e1 = self._e(self.z, self.pos, self.cell)
        e2 = self._e(self.z, self.pos+shift, self.cell)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-9, rtol=1e-9))

    def test_permutation_invariance(self):
        p = torch.tensor([2, 0, 3, 1])
        e1 = self._e(self.z, self.pos, self.cell)
        e2 = self._e(self.z[p], self.pos[p], self.cell)
        self.assertTrue(torch.allclose(e1, e2, atol=1e-9, rtol=1e-9))

    def test_force_finite_difference(self):
        _, f, _ = energy_force_stress(self.model, self.z, self.pos, self.cell, create_graph=False,
                                      pbc=PBC, image_shifts=SHIFTS)
        h = 1e-5
        for atom, axis in ((0, 0), (1, 2), (3, 1)):
            pp = self.pos.clone(); pm = self.pos.clone()
            pp[atom, axis] += h; pm[atom, axis] -= h
            fd = -(float(self._e(self.z, pp, self.cell)) - float(self._e(self.z, pm, self.cell)))/(2*h)
            self.assertAlmostEqual(float(f[atom, axis]), fd, places=6)

    def test_stress_finite_difference(self):
        _, _, s = energy_force_stress(self.model, self.z, self.pos, self.cell, create_graph=False,
                                      pbc=PBC, image_shifts=SHIFTS)
        h = 1e-5
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            ep = torch.zeros((3, 3), dtype=torch.float64)
            if a == b:
                ep[a, a] = h
            else:
                ep[a, b] = ep[b, a] = 0.5*h
            fd = (float(self._e(self.z, self.pos, self.cell, strain=ep))
                  - float(self._e(self.z, self.pos, self.cell, strain=-ep)))/(2*h*self.volume)
            self.assertAlmostEqual(float(s[a, b]), fd, places=7)

    def test_checkpoint_config_round_trip(self):
        # v0.6.7: the constructor default is on.
        self.assertTrue(APUFInvariant(**CONFIG).radial_scalars)
        on = APUFInvariant(**CONFIG, radial_scalars=True)
        new_config={**CONFIG,"radial_scalars":True,"radial_species":True,
                    "angular_quadrupole":True,"angular_species_rank":4}
        restored = model_from_config(new_config)
        restored.load_state_dict(on.state_dict(), strict=True)
        self.assertTrue(restored.radial_scalars)
        off = APUFInvariant(**CONFIG, radial_scalars=False,
                            radial_species=False, angular_quadrupole=False, angular_species_rank=0)
        self.assertFalse(model_from_config({**CONFIG, "radial_scalars": False}).radial_scalars)
        # Pre-v0.6.6 checkpoints carry no radial_scalars key and were trained
        # with the feature off: model_from_config must rebuild them flag-off.
        legacy = model_from_config(dict(CONFIG))
        self.assertFalse(legacy.radial_scalars)
        legacy.load_state_dict(off.state_dict(), strict=True)


class RadialScalarsOffRegressionTests(unittest.TestCase):
    """Flag off must reproduce the frozen v0.6.5 model exactly."""

    def test_flag_off_matches_frozen_v065(self):
        ref_mod = _load_v065()
        torch.manual_seed(1234)
        ref = ref_mod.APUFInvariant(**CONFIG).double()
        torch.manual_seed(1234)
        new = APUFInvariant(**CONFIG, radial_scalars=False,
                            radial_species=False, angular_quadrupole=False, angular_species_rank=0).double()

        # Identical parameter names, shapes and initial values (checkpoint compatible).
        ref_sd, new_sd = ref.state_dict(), new.state_dict()
        self.assertEqual(list(ref_sd), list(new_sd))
        for key in ref_sd:
            self.assertTrue(torch.equal(ref_sd[key], new_sd[key]), key)

        z = torch.tensor([3, 3, 8, 1], dtype=torch.long)
        pos = torch.tensor([[0.1, 0.2, 0.3], [1.6, 0.3, 0.4],
                            [0.4, 1.7, 0.5], [2.0, 2.0, 1.1]], dtype=torch.float64)
        cell = torch.tensor([[6.0, 0.0, 0.0], [-0.3, 5.9, 0.0], [0.2, 0.1, 6.1]],
                            dtype=torch.float64)
        for shifts in (SHIFTS, None):  # cached-shift and internal-shift paths
            e_ref, f_ref, s_ref = ref_mod.energy_force_stress(ref, z, pos, cell, create_graph=False,
                                                              pbc=PBC, image_shifts=shifts)
            e_new, f_new, s_new = energy_force_stress(new, z, pos, cell, create_graph=False,
                                                      pbc=PBC, image_shifts=shifts)
            # Same forward op sequence -> bitwise-equal energy.
            self.assertTrue(torch.equal(e_ref, e_new))
            # Derivatives to float64 round-off.
            self.assertTrue(torch.allclose(f_ref, f_new, atol=1e-13, rtol=1e-12))
            self.assertTrue(torch.allclose(s_ref, s_new, atol=1e-13, rtol=1e-12))


if __name__ == "__main__":
    unittest.main(verbosity=2)
