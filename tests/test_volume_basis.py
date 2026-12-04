"""Stage s24 V1: the volume basis in the model and the trainer (torch; GPU host).

Carrying assertions:
  * zero at initialisation: every basis gives bitwise the E/F/S of `off` with the same weights;
  * for each monomial (v, v2, inv, ln) and preset, dE/dV of the model's volume energy equals the
    analytic form (src/volume_basis.py) and a float64 central difference of E(V);
  * the stress the basis adds equals the analytic dE_vol/dV · I = −P · I (float64), forces unchanged;
  * the audit preset's pressure has exactly the γ + α·v − β/v shape with the documented coefficients;
  * non-positive volume per atom raises instead of producing NaN;
  * `off` is the v0.7.2 model: no new parameter, legacy configs load strictly, 80 601 parameters
    at the default architecture, and the forward returns the sparse-path energy bitwise;
  * the trainer records the basis and v0 in the checkpoint config and provenance.
"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from ase.io import read

import train_apuf
from src import volume_basis as vb
from src.apuf_invariant import (APUFInvariant, energy_force_stress, energy_force_stress_batch,
                                model_from_config)

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(max_z=118, hidden=8, rank=2, radial_channels=2, angular_species_rank=2)
V0 = 20.0
SPECS = ("v", "v2", "inv", "ln", "audit", "linear_inverse")


def li(n):
    """Frames from examples/Li.xyz; a synthetic calculator is attached when the file supplies no
    labels, because these tests compare model-to-model and never use the reference values."""
    import numpy as np
    from ase.calculators.singlepoint import SinglePointCalculator
    frames = read(str(ROOT / "examples" / "Li.xyz"), index=f":{n}")
    for a in frames:
        ok = True
        for prop in ("energy", "forces", "stress"):
            try:
                a.get_potential_energy() if prop == "energy" else (
                    a.get_forces() if prop == "forces" else a.get_stress())
            except Exception:
                ok = False
        if not ok:
            a.calc = SinglePointCalculator(
                a, energy=-1.0 * len(a), forces=np.zeros((len(a), 3)), stress=np.zeros(6))
    return frames


def cache64(frames):
    cache = train_apuf.make_cache(frames, torch.device("cpu"), 5.0, neighbor_skin=0.5)
    return [dict(item, pos=item["pos"].double(), cell=item["cell"].double(),
                 edge_shifts=item["edge_shifts"].double()) for item in cache]


def models(basis, seed=3):
    torch.manual_seed(seed)
    off = APUFInvariant(**SMALL).double()
    torch.manual_seed(seed)
    on = APUFInvariant(**SMALL, volume_basis=basis, volume_basis_v0=V0).double()
    return off, on


def set_coefficients(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.volume_coeff.copy_(0.3 * torch.randn(model.volume_coeff.shape, generator=g, dtype=model.volume_coeff.dtype))


def coefficient_dict(model, elements):
    """{element: {monomial: weight}} read from the model (weights in eV)."""
    table = model.volume_coeff.detach().double()
    return {int(z): {t: float(table[int(z), k]) for k, t in enumerate(model.volume_terms)} for z in elements}


def efs(model, item, compute_stress=True):
    return energy_force_stress(model, item["z"], item["pos"], item["cell"], create_graph=False, pbc=item["pbc"],
                               compute_stress=compute_stress, edge_index=item["edge_index"],
                               edge_shifts=item["edge_shifts"])


class InitialisationTests(unittest.TestCase):
    def test_zero_at_initialisation_is_bitwise_off(self):
        cache = cache64(li(3))
        for basis in SPECS:
            off, on = models(basis)
            self.assertEqual(tuple(on.volume_coeff.shape), (119, len(vb.resolve(basis))))
            self.assertTrue(bool((on.volume_coeff == 0).all()))
            off_state = off.state_dict()
            on_state = on.state_dict()
            self.assertEqual(set(on_state) - set(off_state), {"volume_coeff"})
            for key, tensor in off_state.items():
                self.assertTrue(torch.equal(on_state[key], tensor), key)    # no RNG draw moved
            for item in cache:
                for a, b in zip(efs(off, item), efs(on, item)):
                    self.assertTrue(torch.equal(a, b), basis)

    def test_off_is_the_v072_model(self):
        model = APUFInvariant()
        self.assertIsNone(model.volume_coeff)
        self.assertEqual(model.volume_basis, "off")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 80601)
        self.assertNotIn("volume_coeff", model.state_dict())
        legacy = dict(max_z=118, hidden=64, rank=8, radial_channels=4, cutoff=5.0, radial_scalars=True,
                      radial_species=True, angular_quadrupole=True, angular_species_rank=4)
        loaded = model_from_config(legacy)
        loaded.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(loaded.volume_basis, "off")
        small = APUFInvariant(**SMALL).double()
        item = cache64(li(1))[0]
        z = item["z"]
        direct = small._forward_sparse(z, item["pos"], item["cell"], item["edge_index"], item["edge_shifts"])
        self.assertTrue(torch.equal(small(z, item["pos"], item["cell"], pbc=item["pbc"],
                                          edge_index=item["edge_index"], edge_shifts=item["edge_shifts"]), direct))

    def test_config_round_trip(self):
        _, on = models("audit")
        set_coefficients(on)
        config = dict(SMALL, radial_scalars=True, radial_species=True, angular_quadrupole=True,
                      volume_basis="audit", volume_basis_v0=V0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            torch.save({"state_dict": on.state_dict(), "config": config}, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        rebuilt = model_from_config(saved["config"]).double()
        rebuilt.load_state_dict(saved["state_dict"], strict=True)
        self.assertEqual((rebuilt.volume_basis, rebuilt.volume_basis_v0), ("audit", V0))
        self.assertEqual(rebuilt.volume_terms, ("v", "v2", "ln"))
        self.assertTrue(torch.equal(rebuilt.volume_coeff, on.volume_coeff))
        with self.assertRaises(RuntimeError):                                # basis mismatch is caught
            model_from_config(dict(SMALL)).load_state_dict(saved["state_dict"], strict=True)
        with self.assertRaisesRegex(ValueError, "withdrawn"):                # draft name refused
            model_from_config(dict(SMALL, volume_basis="cubic", volume_basis_v0=V0))


class DerivativeTests(unittest.TestCase):
    def test_model_volume_energy_and_dEdV_match_analytic_and_central_difference(self):
        item = cache64(li(1))[0]
        z = item["z"]
        elements = sorted(set(int(x) for x in z))
        counts = {e: int((z == e).sum()) for e in elements}
        for basis in SPECS:
            _, on = models(basis)
            set_coefficients(on)
            coeff = coefficient_dict(on, elements)
            volume = float(torch.linalg.det(item["cell"]).abs())

            def e_vol(scale):
                return float(on._volume_energy(z, item["cell"] * scale, item["pbc"]))
            self.assertAlmostEqual(e_vol(1.0), vb.energy(basis, coeff, counts, volume, V0), places=11)
            h = 1e-5                                           # cell scale step; V(s) = s^3 V
            fd = (e_vol(1 + h) - e_vol(1 - h)) / (volume * ((1 + h) ** 3 - (1 - h) ** 3))
            analytic = vb.denergy_dvolume(basis, coeff, counts, volume, V0)
            self.assertLess(abs(fd - analytic), 1e-8 * max(1.0, abs(analytic)) + 1e-12, (basis, fd, analytic))

    def test_stress_from_the_basis_is_dEdV_on_the_diagonal_and_forces_are_unchanged(self):
        """Carrying assertion: S(on) - S(off) == dE_vol/dV · I to 1e-10 (float64), F(on) == F(off), and the
        diagonal equals a central difference of E_on - E_off under isotropic scaling of cell and atoms."""
        cache = cache64(li(3))
        for basis in SPECS:
            off, on = models(basis)
            set_coefficients(on, seed=1)
            for item in cache:
                elements = sorted(set(int(x) for x in item["z"]))
                counts = {e: int((item["z"] == e).sum()) for e in elements}
                volume = float(torch.linalg.det(item["cell"]).abs())
                e0, f0, s0 = efs(off, item)
                e1, f1, s1 = efs(on, item)
                coeff = coefficient_dict(on, elements)
                expected = torch.tensor(vb.stress_contribution(basis, coeff, counts, volume, V0), dtype=torch.float64)
                torch.testing.assert_close(s1 - s0, expected, rtol=1e-10, atol=1e-12)
                self.assertTrue(torch.equal(f1, f0))
                self.assertAlmostEqual(float(e1 - e0), vb.energy(basis, coeff, counts, volume, V0), places=10)
                h = 1e-5

                def e_diff(scale):
                    scaled = dict(item, pos=item["pos"] * scale, cell=item["cell"] * scale)
                    return float(efs(on, scaled, False)[0] - efs(off, scaled, False)[0])
                fd = (e_diff(1 + h) - e_diff(1 - h)) / (volume * ((1 + h) ** 3 - (1 - h) ** 3))
                self.assertLess(abs(fd - float(s1[0, 0] - s0[0, 0])), 1e-7 * max(1.0, abs(fd)), (basis, fd))

    def test_audit_pressure_shape(self):
        """Carrying assertion: P(v) = −(S_on − S_off)_xx at three volumes solves to (γ, α, β) =
        vb.audit_pressure_coefficients(w_v, w_v2, w_ln) and a fourth volume lies on γ + α·v − β/v."""
        item = cache64(li(1))[0]
        off, on = models("audit")
        set_coefficients(on, seed=5)
        w = coefficient_dict(on, [3])[3]
        n = item["natoms"]
        pressures, vs = [], []
        for scale in (0.97, 1.0, 1.04, 1.02):
            scaled = dict(item, pos=item["pos"] * scale, cell=item["cell"] * scale)
            p = -float(efs(on, scaled)[2][0, 0] - efs(off, scaled)[2][0, 0])
            pressures.append(p)
            vs.append(float(torch.linalg.det(scaled["cell"]).abs()) / n)
        rows = torch.tensor([[1.0, v, -1.0 / v] for v in vs[:3]], dtype=torch.float64)
        gamma, alpha, beta = torch.linalg.solve(rows, torch.tensor(pressures[:3], dtype=torch.float64)).tolist()
        expected = vb.audit_pressure_coefficients(w["v"], w["v2"], w["ln"], V0)
        for got, want in zip((gamma, alpha, beta), expected):
            self.assertAlmostEqual(got, want, delta=1e-8 * max(1.0, abs(want)))
        self.assertAlmostEqual(pressures[3], gamma + alpha * vs[3] - beta / vs[3], delta=1e-10)

    def test_non_positive_volume_raises(self):
        item = cache64(li(1))[0]
        _, on = models("audit")
        flat = dict(item, cell=torch.zeros(3, 3, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "non-positive volume"):
            on(flat["z"], flat["pos"], flat["cell"], pbc=flat["pbc"], edge_index=flat["edge_index"],
               edge_shifts=flat["edge_shifts"])
        with self.assertRaisesRegex(ValueError, "non-positive volume"):
            energy_force_stress_batch(on, [item, flat], [False, False], create_graph=False)

    def test_not_fully_periodic_frames_get_no_volume_term(self):
        # pbc is overridden in the cache entry, not on the Atoms object: ASE refuses get_stress()
        # on a partially periodic cell, and the trainer's cache builder reads stress from it.
        cache = cache64(li(2))
        cache[0] = dict(cache[0], pbc=(True, True, False))
        off, on = models("audit")
        set_coefficients(on)
        for a, b in zip(efs(off, cache[0]), efs(on, cache[0])):
            self.assertTrue(torch.equal(a, b))

    def test_batched_path_matches_single_frames_with_mixed_periodicity(self):
        frames = li(4)
        cluster = frames[3][:9].copy()
        cluster.pbc = False
        cluster.cell = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        from ase.calculators.singlepoint import SinglePointCalculator
        cluster.calc = SinglePointCalculator(cluster, energy=-10.0, forces=frames[3].get_forces()[:9])
        cache = cache64(frames[:3] + [cluster])
        cache[1] = dict(cache[1], pbc=(True, True, False))
        _, on = models("audit")
        set_coefficients(on, seed=2)
        flags = [True] * 4
        energies, forces, stresses = energy_force_stress_batch(on, cache, flags, create_graph=True)
        grads = torch.autograd.grad(energies.sum() + sum(s.sum() for s in stresses if s is not None),
                                    [on.volume_coeff])
        self.assertTrue(bool(torch.isfinite(grads[0]).all()))
        for k, item in enumerate(cache):
            e, f, s = efs(on, item)
            torch.testing.assert_close(energies[k].detach(), e, rtol=1e-12, atol=1e-10)
            torch.testing.assert_close(forces[k].detach(), f, rtol=1e-10, atol=1e-12)
            if s is None:
                self.assertIsNone(stresses[k])
            else:
                torch.testing.assert_close(stresses[k].detach(), s, rtol=1e-10, atol=1e-12)


class TrainerTests(unittest.TestCase):
    def train(self, directory, *extra):
        from ase.io import write
        split = Path(directory) / "few.extxyz"
        write(str(split), li(6), format="extxyz")
        out = Path(directory) / "m.pt"
        argv = ["train_apuf.py", "--train", str(split), "--valid", str(split), "--test", str(split),
                "--out", str(out), "--epochs", "1", "--device", "cpu", "--hidden", "8", "--rank", "2",
                "--batch-size", "3", "--max-steps-per-epoch", "6", "--no-cache", *extra]
        with patch.object(sys, "argv", argv), patch("sys.stdout", new=io.StringIO()):
            train_apuf.main()
        return (train_apuf.load_checkpoint(out, "cpu"),
                json.loads((Path(directory) / "training_timing.json").read_text()), split)

    def test_audit_end_to_end_records_basis_and_v0(self):
        with tempfile.TemporaryDirectory() as d:
            saved, summary, split = self.train(d, "--volume-basis", "ln,v2,v", "--stress-components")
            frames = li(6)
        expected_v0 = sum(a.get_volume() / len(a) for a in frames) / len(frames)
        self.assertEqual(saved["config"]["volume_basis"], "audit")                 # canonical spelling
        self.assertAlmostEqual(saved["config"]["volume_basis_v0"], expected_v0, places=9)
        model = model_from_config(saved["config"])
        model.load_state_dict(saved["state_dict"], strict=True)
        self.assertEqual(model.volume_terms, ("v", "v2", "ln"))
        prov = saved["provenance"]["volume_basis"]
        self.assertEqual((prov["basis"], prov["terms"]), ("audit", ["v", "v2", "ln"]))
        self.assertEqual(prov["pressure_per_unit_weight"], {"v": "-1/v0", "v2": "-2*v/v0^2", "ln": "-1/v"})
        self.assertEqual(prov["v0_source"], "mean V/N of fully periodic train frames")
        self.assertEqual(summary["volume_basis"]["active_parameters_added"], 3)    # Li only
        self.assertIn("squared_share", summary["test_metrics"]["stress_components"])
        self.assertFalse(bool((model.volume_coeff == 0).all()))                    # it trained

    def test_explicit_v0_and_off_default(self):
        with tempfile.TemporaryDirectory() as d:
            saved, _, _ = self.train(d, "--volume-basis", "linear", "--volume-basis-v0", "21.5")
        self.assertEqual((saved["config"]["volume_basis"], saved["config"]["volume_basis_v0"]), ("linear", 21.5))
        self.assertEqual(saved["provenance"]["volume_basis"]["v0_source"], "--volume-basis-v0")
        with tempfile.TemporaryDirectory() as d:
            saved, summary, _ = self.train(d)
        self.assertEqual((saved["config"]["volume_basis"], saved["config"]["volume_basis_v0"]), ("off", None))
        self.assertNotIn("volume_coeff", saved["state_dict"])
        self.assertNotIn("stress_components", summary["test_metrics"])
        d = train_apuf.build_arg_parser().parse_args([])
        self.assertEqual((d.volume_basis, d.volume_basis_v0, d.stress_components), ("off", None, False))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            train_apuf.build_arg_parser().parse_args(["--volume-basis", "cubic"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
