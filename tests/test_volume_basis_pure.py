"""Stage s24 V1: the volume basis's monomials, presets, pressure laws, config round trip and
dimensions (pure standard library; the torch model is tested in tests/test_volume_basis.py)."""
import math
import unittest

from src import volume_basis as vb

W = {3: {"v": 0.37, "v2": -0.21, "inv": 0.05, "ln": -0.3}, 8: {"v": -0.12, "v2": 0.44, "inv": -0.3, "ln": 0.2}}
COUNTS = {3: 12, 8: 4}
SINGLE = ["v", "v2", "inv", "ln"]
ALL_SPECS = SINGLE + ["audit", "linear", "inverse", "linear_inverse", "v,ln", "v2,inv"]


def solve3(rows, rhs):
    """Gaussian elimination for a 3×3 system (pure python, partial pivoting)."""
    a = [list(r) + [b] for r, b in zip(rows, rhs)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        for r in range(3):
            if r != c:
                f = a[r][c] / a[c][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return [a[r][3] / a[r][r] for r in range(3)]


class SpecTests(unittest.TestCase):
    def test_presets_and_no_constant(self):
        self.assertEqual(vb.MONOMIALS, ("v", "v2", "inv", "ln"))
        self.assertEqual(vb.PRESETS["audit"], ("v", "v2", "ln"))
        self.assertEqual(vb.PRESETS["linear_inverse"], ("v", "inv"))
        self.assertNotIn("c", vb.MONOMIALS)
        self.assertEqual(vb.active_parameters("audit", [3] * 16), 3)          # one element: 3
        self.assertEqual(vb.active_parameters("linear", [3, 8, 8]), 2)
        self.assertEqual(vb.active_parameters("off", [3, 8]), 0)

    def test_comma_lists_are_canonical(self):
        self.assertEqual(vb.normalize("ln, v2 ,v"), "audit")
        self.assertEqual(vb.normalize("inv,v"), "linear_inverse")
        self.assertEqual(vb.normalize("ln,v"), "v,ln")
        self.assertEqual(vb.resolve("ln,v"), ("v", "ln"))
        for bad in ("", "v,v", "c", "v,c", "quartic"):
            with self.assertRaises(ValueError):
                vb.resolve(bad)

    def test_withdrawn_cubic_is_refused(self):
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            vb.resolve("cubic")
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            vb.config_entries({"volume_basis": "cubic", "volume_basis_v0": 20.0})


class PressureTests(unittest.TestCase):
    v0 = 19.7

    def test_each_monomial_pressure_matches_its_closed_form(self):
        """One element, unit weight: P = −m'(v) equals the table in the module docstring."""
        closed = {"v": lambda v: -1 / self.v0, "v2": lambda v: -2 * v / self.v0 ** 2,
                  "inv": lambda v: self.v0 / v ** 2, "ln": lambda v: -1 / v}
        for m in SINGLE:
            for natoms, volume in ((16, 280.0), (16, 352.0), (2, 41.0)):
                v = volume / natoms
                p = vb.pressure(m, {3: {m: 1.0}}, {3: natoms}, volume, self.v0)
                self.assertAlmostEqual(p, closed[m](v), places=14, msg=m)

    def test_stress_is_analytic_and_matches_central_difference_float64(self):
        """Carrying assertion: for every monomial and preset, the stress the basis adds is
        dE/dV · I with dE/dV analytic == −P == central difference of E(V) to 1e-9 relative.
        Step h = 1e-5·V: truncation ~ (h/V)^2 = 1e-10, rounding ~ 1e-16·|E|/h."""
        for spec in ALL_SPECS:
            for volume in (180.0, 315.2, 410.0):
                h = 1e-5 * volume
                fd = (vb.energy(spec, W, COUNTS, volume + h, self.v0)
                      - vb.energy(spec, W, COUNTS, volume - h, self.v0)) / (2 * h)
                analytic = vb.denergy_dvolume(spec, W, COUNTS, volume, self.v0)
                self.assertTrue(math.isclose(fd, analytic, rel_tol=1e-9, abs_tol=1e-15), (spec, volume, fd, analytic))
                self.assertEqual(vb.pressure(spec, W, COUNTS, volume, self.v0), -analytic)
                s = vb.stress_contribution(spec, W, COUNTS, volume, self.v0)
                self.assertEqual([s[i][i] for i in range(3)], [analytic] * 3)
                self.assertEqual([s[i][j] for i in range(3) for j in range(3) if i != j], [0.0] * 6)

    def test_audit_preset_gives_exactly_gamma_plus_alpha_v_minus_beta_over_v(self):
        """Carrying assertion: P at three volumes determines (γ, α, β) of γ + α·v − β/v; they equal
        audit_pressure_coefficients(w) = (−w_v/v0, −2 w_v2/v0^2, w_ln), and a fourth volume lies
        on the same curve (the shape is exact, not a fit)."""
        w = {"v": 0.37, "v2": -0.21, "ln": -0.3}
        n = 16
        vols = [17.0, 21.0, 26.0]
        p = [vb.pressure("audit", {3: w}, {3: n}, v * n, self.v0) for v in vols]
        gamma, alpha, beta = solve3([[1.0, v, -1.0 / v] for v in vols], p)
        expected = vb.audit_pressure_coefficients(w["v"], w["v2"], w["ln"], self.v0)
        for got, want in zip((gamma, alpha, beta), expected):
            self.assertAlmostEqual(got, want, places=12)
        v4 = 23.5
        self.assertAlmostEqual(vb.pressure("audit", {3: w}, {3: n}, v4 * n, self.v0),
                               gamma + alpha * v4 - beta / v4, places=13)

    def test_multi_element_uses_composition_averaged_weights(self):
        volume, n = 320.0, 16
        avg = {m: sum(COUNTS[e] * W[e][m] for e in COUNTS) / n for m in vb.MONOMIALS}
        for spec in ALL_SPECS:
            self.assertAlmostEqual(vb.pressure(spec, W, COUNTS, volume, self.v0),
                                   vb.pressure(spec, {0: avg}, {0: n}, volume, self.v0), places=13)


class DimensionTests(unittest.TestCase):
    def test_units_and_extensivity(self):
        """Every monomial is dimensionless, so E is unchanged when V and v0 change unit together;
        E is extensive at fixed v and dE/dV is intensive."""
        lam = 1.0 / 0.529177210903 ** 3
        doubled = {k: 2 * c for k, c in COUNTS.items()}
        for spec in ALL_SPECS:
            e = vb.energy(spec, W, COUNTS, 300.0, 20.0)
            self.assertAlmostEqual(vb.energy(spec, W, COUNTS, 300.0 * lam, 20.0 * lam), e, places=12)
            self.assertAlmostEqual(vb.energy(spec, W, doubled, 600.0, 20.0), 2 * e, places=12)
            self.assertAlmostEqual(vb.denergy_dvolume(spec, W, doubled, 600.0, 20.0),
                                   vb.denergy_dvolume(spec, W, COUNTS, 300.0, 20.0), places=14)

    def test_non_positive_volume_fails_loudly(self):
        for spec in ("audit", "inverse", "ln", "v"):
            for bad in (0.0, -5.0):
                with self.assertRaises(ValueError):
                    vb.energy(spec, W, COUNTS, bad, 20.0)
        frames = [(320.0, 16, (True,) * 3), (0.0, 16, (True,) * 3), (0.0, 9, (False,) * 3),
                  (float("nan"), 4, (True,) * 3)]
        self.assertEqual(vb.nonpositive_volume_frames(frames), [1, 3])


class ConfigTests(unittest.TestCase):
    def test_legacy_config_is_off(self):
        legacy = dict(max_z=118, hidden=64, rank=8, radial_channels=4, cutoff=5.0)
        self.assertEqual(vb.config_entries(legacy), ("off", None))

    def test_round_trip(self):
        for spec in ALL_SPECS:
            canonical, v0 = vb.check(spec, 20.25)
            self.assertEqual(vb.config_entries({"volume_basis": canonical, "volume_basis_v0": v0}),
                             (canonical, 20.25))
            self.assertEqual(vb.resolve(canonical), vb.resolve(spec))
        self.assertEqual(vb.check("off", 20.0), ("off", None))

    def test_invalid_v0(self):
        for bad in (None, 0.0, -3.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                vb.check("audit", bad)

    def test_reference_volume_uses_fully_periodic_frames_only(self):
        frames = [(320.0, 16, (True, True, True)), (500.0, 10, (True, True, False)),
                  (40.0, 2, (True, True, True)), (0.0, 9, (False, False, False))]
        self.assertAlmostEqual(vb.reference_volume_per_atom(frames), 20.0)
        with self.assertRaises(ValueError):
            vb.reference_volume_per_atom(frames[1:2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
