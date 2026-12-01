"""v0.7.1 S3: training skin 1e-3 A, a float32 margin rather than a proof.

The fixture (tools/diagnose_v071.straddle_fixture) holds a pair whose float64
distance is outside the cutoff while the model's float32 recomputation is
inside. Each test names the mutation it catches.
"""
import importlib.util
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ase.io import read

from src.apuf_invariant import APUFInvariant, energy_force_stress, model_from_config
from src.neighbors import (
    CachedNeighborGraph, LEGACY_SKIN, build_neighbor_graph, edge_rows,
    float32_distance_error_bound, precision_safe_skin,
)
from train_apuf import TRAINING_NEIGHBOR_SKIN, build_arg_parser, make_cache, training_sample_loss

ROOT = Path(__file__).resolve().parents[1]
LI_SAMPLE = ROOT/"examples"/"Li.xyz"
_spec = importlib.util.spec_from_file_location("diagnose_v071", ROOT/"tools"/"diagnose_v071.py")
diagnose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnose)

CUTOFF = 5.0
RTOL = 1e-5
ATOL = {"energy_per_atom": 1e-6, "force": 1e-6, "stress": 1e-8}
CPU = torch.device("cpu")


def default_model(seed=0):
    """Float32 model with the trainer's default (v0.7.0) architecture."""
    d = build_arg_parser().parse_args([])
    torch.manual_seed(seed)
    return APUFInvariant(max_z=118, hidden=d.hidden, rank=d.rank, radial_channels=d.radial_channels,
                         cutoff=CUTOFF, radial_scalars=d.radial_scalars, radial_species=d.radial_species,
                         angular_quadrupole=d.angular_quadrupole,
                         angular_species_rank=d.angular_species_rank).float()


def has_pair_edge(atoms, skin, i=0, j=1):
    ei, es = build_neighbor_graph(atoms, CUTOFF, skin)
    rows = edge_rows(ei.numpy(), es.numpy()).tolist()
    return [i, j, 0, 0, 0] in rows


def predict(model, item):
    e, f, s = energy_force_stress(model, item["z"], item["pos"], item["cell"], create_graph=False,
                                  pbc=item["pbc"], compute_stress=True,
                                  edge_index=item["edge_index"], edge_shifts=item["edge_shifts"])
    return {"energy_per_atom": e.detach().double().numpy()/item["natoms"],
            "force": f.detach().double().numpy(), "stress": s.detach().double().numpy()}


class StraddleFixtureTests(unittest.TestCase):
    def setUp(self):
        self.atoms, self.info = diagnose.straddle_fixture(CUTOFF)

    def test_fixture_is_a_genuine_float32_straddle(self):
        """Catches: a fixture that no longer straddles (e.g. float64 or
        rounded-to-cutoff coordinates), and a builder that ignores the skin.
        Skin 0 must drop the pair; skin 1e-3 must keep it."""
        p64 = self.atoms.positions
        d64 = float(np.linalg.norm(p64[0]-p64[1]))
        p32 = torch.tensor(p64, dtype=torch.float32)
        lat32 = torch.tensor(self.atoms.cell.array, dtype=torch.float32)
        d32 = float(torch.linalg.vector_norm(p32[0]-(p32[1]+torch.zeros(3)@lat32)))
        self.assertGreater(d64, CUTOFF)
        self.assertLess(d64, CUTOFF+TRAINING_NEIGHBOR_SKIN)
        self.assertLess(d32, CUTOFF)
        self.assertFalse(has_pair_edge(self.atoms, 0.0))
        self.assertTrue(has_pair_edge(self.atoms, TRAINING_NEIGHBOR_SKIN))
        self.assertTrue(has_pair_edge(self.atoms, LEGACY_SKIN))

    def test_precision_guard_keeps_small_skin_for_fixture_and_li(self):
        """Catches: a guard so loose that it escalates every structure (S3
        would silently become a no-op)."""
        frames = read(str(LI_SAMPLE), index="0:63")
        for atoms in [self.atoms]+frames:
            skin, escalated = precision_safe_skin(atoms.positions, atoms.cell.array, atoms.pbc,
                                                  CUTOFF, TRAINING_NEIGHBOR_SKIN)
            self.assertFalse(escalated)
            self.assertEqual(skin, TRAINING_NEIGHBOR_SKIN)

    def test_precision_guard_escalates_large_coordinates(self):
        """Catches: a guard that ignores coordinate magnitude. Rigidly
        translated by 2e4 A, float32 spacing is ~2e-3 A, more than the 1e-3
        margin; the structure must fall back to at least the legacy skin."""
        from ase.calculators.singlepoint import SinglePointCalculator
        atoms = read(str(LI_SAMPLE), index="0:1")[0]
        labels = {"energy": atoms.get_potential_energy(), "forces": atoms.get_forces(),
                  "stress": atoms.get_stress(voigt=False)}
        atoms.positions += 2.0e4
        atoms.calc = SinglePointCalculator(atoms, **labels)
        self.assertGreater(float32_distance_error_bound(atoms.positions, atoms.cell.array, atoms.pbc,
                                                        CUTOFF+TRAINING_NEIGHBOR_SKIN),
                           0.5*TRAINING_NEIGHBOR_SKIN)
        skin, escalated = precision_safe_skin(atoms.positions, atoms.cell.array, atoms.pbc,
                                              CUTOFF, TRAINING_NEIGHBOR_SKIN)
        self.assertTrue(escalated)
        self.assertGreaterEqual(skin, LEGACY_SKIN)
        stats = {}
        item = make_cache([atoms], CPU, CUTOFF, neighbor_skin=TRAINING_NEIGHBOR_SKIN, stats=stats)[0]
        self.assertEqual(stats["skin_escalated"], 1)
        # The cached graph itself must be built with the escalated skin.
        legacy_edges, _ = build_neighbor_graph(atoms, CUTOFF, LEGACY_SKIN)
        self.assertGreaterEqual(item["edge_index"].shape[1], legacy_edges.shape[1])

    def test_per_frame_energy_force_stress_parity_small_vs_legacy_skin(self):
        """Per-frame E/atom and per-component F, S at rtol 1e-5 and atol
        1e-6 eV/atom, 1e-6 eV/A, 1e-8 eV/A^3, skin 1e-3 vs 0.5, on the
        straddle fixture and the first 8 Li frames. Catches: edges inside the
        cutoff missing from the small-skin graph, a make_cache that builds to
        the bare cutoff (the straddling edge must be in the cached graph), or
        a model mask that lets edges beyond the cutoff contribute."""
        model = default_model()
        frames = [self.atoms]+read(str(LI_SAMPLE), index="0:8")
        small = make_cache(frames, CPU, CUTOFF, neighbor_skin=TRAINING_NEIGHBOR_SKIN)
        legacy = make_cache(frames, CPU, CUTOFF, neighbor_skin=LEGACY_SKIN)
        fixture_rows = edge_rows(small[0]["edge_index"].numpy(),
                                 small[0]["edge_shifts"].numpy()).tolist()
        self.assertIn([0, 1, 0, 0, 0], fixture_rows)
        for index, (a, b) in enumerate(zip(small, legacy)):
            self.assertLess(a["edge_index"].shape[1], b["edge_index"].shape[1])
            pa, pb = predict(model, a), predict(model, b)
            for key in ATOL:
                with self.subTest(frame=index, quantity=key):
                    np.testing.assert_allclose(pa[key], pb[key], rtol=RTOL, atol=ATOL[key])

    def test_training_gradient_parity_on_fixture(self):
        """grad-parity on the straddle fixture through the tool: parameter
        gradients of the training loss (create_graph=True, backward) agree
        between skin 0.5 and 1e-3 within rtol 1e-4 / atol 1e-7, and the two
        configurations really have different graphs."""
        with patch("sys.stdout", new_callable=io.StringIO):
            code = diagnose.main(["grad-parity", "--random-init-seed", "0", "--fixture", "straddle",
                                  "--skins", "0.5", "0.001", "--device", "cpu", "--tf32", "off",
                                  "--json-out", str(Path(self._tmp())/"gp.json")])
        import json
        report = json.loads((Path(self._tmp())/"gp.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(report["verdict"], "PASS")
        self.assertGreater(report["edges"][0], report["edges"][1])

    def _tmp(self):
        if not hasattr(self, "_tmpdir"):
            import tempfile
            self._tmpdir = tempfile.mkdtemp(prefix="apuf_s3_")
            self.addCleanup(__import__("shutil").rmtree, self._tmpdir, True)
        return self._tmpdir


class DefaultsAndCompatibilityTests(unittest.TestCase):
    def test_training_and_md_skin_defaults(self):
        """Catches: changing the inference/MD skin, or the trainer default
        drifting from 1e-3 / ASE builder."""
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.neighbor_skin, 1e-3)
        self.assertEqual(args.neighbor_builder, "ase")
        self.assertEqual(CachedNeighborGraph(CUTOFF).skin, 0.5)

    def test_v070_checkpoint_loads_strictly(self):
        """A checkpoint saved with the v0.7.0 trainer config loads strictly
        and evaluates identically. Catches: any state_dict key change."""
        config = {"max_z": 118, "hidden": 64, "rank": 8, "radial_channels": 4, "cutoff": 5.0,
                  "radial_scalars": True, "radial_species": True, "angular_quadrupole": True,
                  "angular_species_rank": 4}
        torch.manual_seed(3)
        saved = APUFInvariant(**config).float()
        buffer = io.BytesIO()
        torch.save({"state_dict": saved.state_dict(), "config": config, "code_version": "0.7.0"}, buffer)
        buffer.seek(0)
        ckpt = torch.load(buffer, weights_only=False)
        loaded = model_from_config(ckpt["config"]).float()
        loaded.load_state_dict(ckpt["state_dict"], strict=True)
        item = make_cache(read(str(LI_SAMPLE), index="0:1"), CPU, CUTOFF)[0]
        a, b = predict(saved, item), predict(loaded, item)
        for key in ATOL:
            np.testing.assert_array_equal(a[key], b[key])

    def test_training_sample_loss_matches_v070_inline_loss(self):
        """The extracted per-sample loss equals the v0.7.0 inline expression.
        Catches: a stress term divided by batch size instead of the number of
        stress samples, or a dropped lambda."""
        model = default_model(seed=4)
        item = make_cache(read(str(LI_SAMPLE), index="0:1"), CPU, CUTOFF)[0]
        lam_e, lam_f, lam_s, batch_n, stress_n = 1.0, 10.0, 7.0, 8, 2
        loss, le, lf, ls = training_sample_loss(model, item, True, batch_n, stress_n, lam_e, lam_f, lam_s)
        e, f, s = energy_force_stress(model, item["z"], item["pos"], item["cell"], create_graph=True,
                                      pbc=item["pbc"], compute_stress=True,
                                      edge_index=item["edge_index"], edge_shifts=item["edge_shifts"])
        ref_le = (e/item["natoms"]-item["energy"]/item["natoms"]).square()
        ref_lf = (f-item["force"]).square().mean()
        ref_ls = (s-item["stress"]).square().mean()
        ref = (lam_e*ref_le+lam_f*ref_lf)/batch_n+lam_s*ref_ls/stress_n
        torch.testing.assert_close(loss, ref)
        no_stress = training_sample_loss(model, item, False, batch_n, stress_n, lam_e, lam_f, lam_s)
        self.assertIsNone(no_stress[3])
        torch.testing.assert_close(no_stress[0], (lam_e*ref_le+lam_f*ref_lf)/batch_n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
