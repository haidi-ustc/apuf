"""Stage s24 V3: label self-consistency probe (numpy + ASE; no torch, no model).

EMT Cu supplies labels that are consistent by construction: the energy–volume residual must
vanish to the probe's path error, and scaling the stress labels by 1.1 must show up."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

HAVE = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("ase") is not None

if HAVE:
    import numpy as np
    from tools import stress_label_probe as probe_mod


def emt_frames(count=10, strain_step=5e-4, noise=0.003, seed=0, lattice=3.5):
    """Compressed Cu (a = 3.5 Å, |σ_h| of order 1e-2 eV/Å^3, a stiff frame) along a strain path."""
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.calculators.singlepoint import SinglePointCalculator
    rng = np.random.default_rng(seed)
    base = bulk("Cu", "fcc", a=lattice, cubic=True).repeat((2, 1, 1))
    base.rattle(0.05, seed=1)
    frames = []
    for k in range(count):
        atoms = base.copy()
        eps = np.eye(3) * strain_step * k + rng.normal(0.0, 1e-4, (3, 3))
        atoms.set_cell(base.cell.array @ (np.eye(3) + 0.5 * (eps + eps.T)), scale_atoms=True)
        atoms.positions += rng.normal(0.0, noise, atoms.positions.shape)
        atoms.calc = EMT()
        e, f, s = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
        atoms.calc = SinglePointCalculator(atoms, energy=e, forces=f, stress=s)
        frames.append(atoms)
    return frames


@unittest.skipUnless(HAVE, "numpy/ase not installed")
class PrecisionTests(unittest.TestCase):
    def test_half_ulp(self):
        self.assertAlmostEqual(probe_mod.half_ulp("-0.0398"), 5e-5, places=18)
        self.assertAlmostEqual(probe_mod.half_ulp("1.5e-3"), 5e-5, places=18)
        self.assertEqual(probe_mod.half_ulp("12"), 0.5)
        self.assertIsNone(probe_mod.half_ulp("abc"))

    def test_header_parsing_symmetry_flag_and_truncated_tail(self):
        text = ('1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.25 '
                'stress="0.10 0.02 0.00 0.04 0.20 0.00 0.00 0.00 0.30" pbc="T T T"\n'
                'Li 0 0 0 0.001 0.000 0.000\n'
                '1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.2500 '
                'stress="0.1000 0.0200 0.0000 0.0200 0.2000 0.0000 0.0000 0.0000 0.3000" pbc="T T T"\n'
                'Li 0.1 0 0 0.00100 0.00000 0.00000\n'
                '2\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 energy=0 pbc="T T T"\nLi 0 0 0\n')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.extxyz"
            path.write_text(text, encoding="utf-8")
            meta = probe_mod.header_precision(path)
            self.assertEqual(len(meta), 2)                                  # truncated third frame dropped
            self.assertAlmostEqual(meta[0]["energy"], 5e-3)
            self.assertAlmostEqual(meta[1]["stress"], 5e-5)
            self.assertAlmostEqual(meta[0]["force"], 5e-4)
            frames = probe_mod.load_frames([path])
        rows = probe_mod.symmetry_check(frames)
        self.assertEqual([r["flagged"] for r in rows], [True, False])     # 0.02 vs 0.04 printed to ±0.005
        self.assertAlmostEqual(rows[0]["asym_eV_A3"], 0.02, places=12)


@unittest.skipUnless(HAVE, "numpy/ase not installed")
class ConsistencyTests(unittest.TestCase):
    def run_probe(self, frames, **kw):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "emt.extxyz"
            from ase.io import write
            write(str(path), frames, format="extxyz")
            loaded = probe_mod.load_frames([path])
        for f in loaded:
            f["stress"] = f["stress"] * kw.pop("scale", 1.0) if "scale" in kw else f["stress"]
        return loaded

    def test_consistent_labels_pass_and_scaled_stress_is_detected(self):
        """Carrying assertion: consistent EMT labels give |δσ_h| < 1e-4 eV/Å^3 for |ΔV|/V <= 1 %
        (the probe's third-order path error; measured ~4e-5 rms, i.e. < 2 % of a 0.005 eV/Å^3
        model error); stress labels scaled by 1.1 give an rms δσ_h at least 20x larger."""
        frames = self.run_probe(emt_frames())
        good = probe_mod.probe(frames, focus_natoms=None, focus_top=3, max_rel_dv=0.01, max_disp=0.3)
        dist = good["consistency"]["rest"]["delta_sigma_h_eV_A3"]
        self.assertGreater(good["consistency"]["rest"]["pairs"] + good["consistency"]["focus"]["pairs"], 5)
        both = [r["delta_sigma_h_eV_A3"] for r in good["pairs"]]
        self.assertLess(max(abs(x) for x in both), 1e-4, dist)
        for f in frames:
            f["stress"] = 1.1 * f["stress"]
        bad = probe_mod.probe(frames, focus_natoms=None, focus_top=3, max_rel_dv=0.01, max_disp=0.3,
                              model_error_rms=0.005)
        rms_bad = (sum(r["delta_sigma_h_eV_A3"] ** 2 for r in bad["pairs"]) / len(bad["pairs"])) ** 0.5
        rms_good = (sum(x * x for x in both) / len(both)) ** 0.5
        self.assertGreater(rms_bad, 20 * rms_good)
        self.assertIn("same_order_as_model_error", bad["verdict"]["rest"])

    def test_pairing_rules(self):
        frames = self.run_probe(emt_frames(count=4))
        supercell = emt_frames(count=1)[0].repeat((1, 2, 1))
        from ase.calculators.emt import EMT
        from ase.calculators.singlepoint import SinglePointCalculator
        supercell.calc = EMT()
        e, f, s = supercell.get_potential_energy(), supercell.get_forces(), supercell.get_stress()
        supercell.calc = SinglePointCalculator(supercell, energy=e, forces=f, stress=s)
        frames += self.run_probe([supercell, emt_frames(count=1)[0]])      # supercell + exact duplicate of 0
        pairs = probe_mod.find_pairs(frames, 1e-4, 0.01, 0.3, 3)
        self.assertTrue(pairs)
        for a, b in pairs:
            self.assertEqual(frames[a]["numbers"], frames[b]["numbers"])
            self.assertNotIn(4, (a, b))                                     # supercell has other N
            self.assertNotEqual({a, b}, {0, 5})                             # exact duplicate (dV = 0)

    def test_path_error_is_third_order(self):
        """The trapezoid residual on consistent labels falls ~ step^3 (documents the probe's floor)."""
        from ase.build import bulk
        from ase.calculators.emt import EMT
        base = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
        base.rattle(0.05, seed=1)

        def frame(atoms):
            atoms.calc = EMT()
            return {"numbers": tuple(atoms.numbers), "natoms": len(atoms), "pbc": (True,) * 3,
                    "cell": atoms.cell.array.copy(), "positions": atoms.positions.copy(),
                    "energy": atoms.get_potential_energy(), "forces": atoms.get_forces(),
                    "stress": atoms.get_stress(voigt=False),
                    "precision": {"energy": None, "stress": None, "force": None}}
        residual = []
        for h in (3e-3, 1e-3):
            b = base.copy()
            b.set_cell(base.cell.array @ (np.eye(3) * (1 + h)), scale_atoms=True)
            residual.append(abs(probe_mod.pair_residual(frame(base.copy()), frame(b))["residual_eV"]))
        self.assertGreater(residual[0] / residual[1], 3 ** 2.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
