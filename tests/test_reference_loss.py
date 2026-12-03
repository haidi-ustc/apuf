"""Stage s24 I3: the framework-free reference loss (pure standard library, no torch)."""
import random
import unittest

from tools import reference_loss as ref


def frame(n, e_pred, e_label, f_pred, f_label, s_pred=None, s_label=None):
    return {"natoms": n, "energy_pred": e_pred, "energy_label": e_label,
            "force_pred": f_pred, "force_label": f_label, "stress_pred": s_pred, "stress_label": s_label}


def eye(x):
    return [[x if r == c else 0.0 for c in range(3)] for r in range(3)]


class ReferenceLossTests(unittest.TestCase):
    def test_hand_computed_terms(self):
        """Catches: pooling forces over atoms, or averaging stress over all frames.
        Carrying assertion: per-frame force mean, then frame mean; stress over the stress set."""
        a = frame(1, 2.0, 1.0, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], eye(3.0), eye(0.0))
        b = frame(2, 0.0, 0.0, [[0.0] * 3, [0.0] * 3], [[0.0] * 3, [0.0] * 3], eye(1.0), None)
        t = ref.terms([a, b])
        self.assertAlmostEqual(t["energy"], (1.0 ** 2 + 0.0) / 2, places=15)
        self.assertAlmostEqual(t["force"], (1.0 / 3 + 0.0) / 2, places=15)   # pooled would be 1/9
        self.assertAlmostEqual(t["stress"], 3 * 9.0 / 9, places=15)          # only frame a is labelled
        self.assertEqual((t["stress_frames"], t["n_S"]), ([0], 1))
        self.assertAlmostEqual(ref.loss([a, b], 1.0, 2.0, 0.5),
                               t["energy"] + 2.0 * t["force"] + 0.5 * t["stress"], places=15)

    def test_stress_set_is_first_labelled_frames_in_order(self):
        frames = [frame(1, 0, 0, [[0] * 3], [[0] * 3], eye(1.0), eye(0.0) if k != 1 else None)
                  for k in range(4)]
        self.assertEqual(ref.stress_set(frames), [0, 2, 3])
        self.assertEqual(ref.stress_set(frames, 2), [0, 2])
        self.assertEqual(ref.stress_set(frames, 0), [])
        self.assertEqual(ref.terms(frames, 0)["stress"], 0.0)

    def test_gradient_matches_central_differences(self):
        """Carrying assertion: analytic dL/d(prediction) equals a central difference
        of ref.loss for every prediction entry of every fixture batch."""
        lam = (1.0, 1.3, 0.07)
        for name, frames, spb in ref.conformance_batches(3):
            grad = ref.gradient(frames, *lam, stress_per_batch=spb)
            rng = random.Random(name)
            for i, f in enumerate(frames):
                checks = [("energy_pred", None)]
                checks += [("force_pred", (rng.randrange(f["natoms"]), rng.randrange(3)))]
                checks += [("stress_pred", (rng.randrange(3), rng.randrange(3)))]
                for key, where in checks:
                    h = 1e-6 * max(1.0, abs(f[key] if where is None else f[key][where[0]][where[1]]))

                    def shifted(delta):
                        g = [dict(x) for x in frames]
                        g[i] = {k: ([list(r) for r in v] if isinstance(v, list) else v) for k, v in f.items()}
                        if where is None:
                            g[i][key] = f[key] + delta
                        else:
                            g[i][key][where[0]][where[1]] += delta
                        return ref.loss(g, *lam, stress_per_batch=spb)
                    numeric = (shifted(h) - shifted(-h)) / (2 * h)
                    gkey = key.split("_")[0]
                    analytic = grad[i][gkey] if where is None else grad[i][gkey][where[0]][where[1]]
                    self.assertAlmostEqual(analytic, numeric, delta=1e-6 * max(1.0, abs(numeric)),
                                           msg=f"{name} frame {i} {key} {where}")

    def test_fixtures_are_deliberately_unequal(self):
        batches = {name: (frames, spb) for name, frames, spb in ref.conformance_batches()}
        sizes = {f["natoms"] for f in batches["all_stress_unequal_N"][0]}
        self.assertEqual(sizes, {2, 8, 32})
        self.assertEqual(len(ref.stress_set(batches["one_stress_label"][0])), 1)
        self.assertEqual(len(ref.stress_set(batches["zero_stress_labels"][0])), 0)
        self.assertEqual(len(batches["partial_final_batch_3"][0]), 3)
        self.assertEqual(batches["stress_per_batch_2_of_8"][1], 2)
        # A pooled force MSE differs from the reference on unequal N and agrees on equal N.
        for name, expect_equal in (("all_stress_unequal_N", False), ("equal_N_all_stress", True)):
            frames = batches[name][0]
            pooled_num = sum((p - q) ** 2 for f in frames for pr, lr in zip(f["force_pred"], f["force_label"])
                             for p, q in zip(pr, lr))
            pooled = pooled_num / sum(3 * f["natoms"] for f in frames)
            same = abs(pooled - ref.terms(frames)["force"]) <= 1e-12 * pooled
            self.assertEqual(same, expect_equal, name)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            ref.terms([frame(2, 0, 0, [[0] * 3], [[0] * 3])])
        with self.assertRaises(ValueError):
            ref.terms([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
