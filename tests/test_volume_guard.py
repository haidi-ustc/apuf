"""Stage s24 I2/I4: --volume-guard parity, the optimizer_update refactor, --envelope-decay and
mandatory provenance in the training summary (torch; run on the GPU host)."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from ase.io import read

import train_apuf
from src.apuf_invariant import APUFInvariant, VOLUME_GUARDS, energy_force_stress, model_from_config
from tools.provenance import REQUIRED_KEYS

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(max_z=118, hidden=8, rank=2, radial_channels=2, angular_species_rank=2)


def li(n):
    return read(str(ROOT / "examples" / "Li.xyz"), index=f":{n}")


class VolumeGuardParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = train_apuf.make_cache(li(4), torch.device("cpu"), 5.0, neighbor_skin=0.5)
        torch.manual_seed(5)
        cls.model = APUFInvariant(**SMALL).double()

    def efs(self, item, guard, cell=None, volume_ok="cached"):
        return energy_force_stress(
            self.model, item["z"], item["pos"].double(), (item["cell"] if cell is None else cell).double(),
            create_graph=False, pbc=item["pbc"], compute_stress=True, image_shifts=item["image_shifts"],
            edge_index=item["edge_index"], edge_shifts=item["edge_shifts"].double(), volume_guard=guard,
            volume_ok=item["volume_ok"] if volume_ok == "cached" else volume_ok)

    def test_all_modes_give_identical_energy_force_stress_float64(self):
        """Carrying assertion: sync, hostside and off agree to 1e-10 (in fact bitwise) in float64."""
        for item in self.cache:
            self.assertIs(item["volume_ok"], True)
            reference = self.efs(item, "sync")
            for guard in VOLUME_GUARDS[1:]:
                for a, b in zip(reference, self.efs(item, guard)):
                    torch.testing.assert_close(a, b, rtol=0.0, atol=1e-10)
                    self.assertTrue(torch.equal(a, b))

    def test_degenerate_cell_is_rejected_by_sync_and_hostside(self):
        item = self.cache[0]
        flat = item["cell"].clone()
        flat[2] = 0.0
        self.assertFalse(train_apuf.host_volume_ok(flat))
        with self.assertRaisesRegex(ValueError, "volume"):
            self.efs(item, "sync", cell=flat)
        with self.assertRaisesRegex(ValueError, "volume"):
            self.efs(item, "hostside", cell=flat, volume_ok=train_apuf.host_volume_ok(flat))
        with self.assertRaisesRegex(ValueError, "volume_ok"):
            self.efs(item, "hostside", volume_ok=None)
        with self.assertRaises(ValueError):
            self.efs(item, "maybe")


def sheared_cell(volume):
    """Lattice rows a=(8,0,0), b=(0,8,0), c=(1,2,cz): normal lengths, nearly coplanar, |det| = volume."""
    return torch.tensor([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [1.0, 2.0, volume / 64.0]], dtype=torch.float64)


class NearDegenerateBatchTests(unittest.TestCase):
    """s24 S2: a fixed batch with one cell just above and one just below MIN_CELL_VOLUME (1e-12 Å^3).

    The near-degenerate frames reuse frame 0's atoms and edge list with the cell replaced: the
    guard and the 1/V division are what is under test, and a neighbour search in a cell this
    flat would need ~1e13 images. volume_ok is evaluated by host_volume_ok on the float32 cell,
    exactly as make_cache stores it."""

    ABOVE, BELOW = 1.5e-12, 0.5e-12

    @classmethod
    def setUpClass(cls):
        cache = train_apuf.make_cache(li(3), torch.device("cpu"), 5.0, neighbor_skin=0.5)
        torch.manual_seed(7)
        cls.model = APUFInvariant(**SMALL).double()
        cls.batch = []
        for item in cache:
            cls.batch.append(dict(item, pos=item["pos"].double(), cell=item["cell"].double(),
                                  edge_shifts=item["edge_shifts"].double()))
        cls.above = dict(cls.batch[0], cell=sheared_cell(cls.ABOVE))
        cls.above["volume_ok"] = train_apuf.host_volume_ok(cls.above["cell"].float())
        cls.below = dict(cls.batch[0], cell=sheared_cell(cls.BELOW))
        cls.below["volume_ok"] = train_apuf.host_volume_ok(cls.below["cell"].float())

    def efs(self, item, guard):
        return energy_force_stress(
            self.model, item["z"], item["pos"], item["cell"], create_graph=False, pbc=item["pbc"],
            compute_stress=True, image_shifts=item["image_shifts"], edge_index=item["edge_index"],
            edge_shifts=item["edge_shifts"], volume_guard=guard, volume_ok=item["volume_ok"])

    def test_cells_straddle_the_threshold_in_float32_and_float64(self):
        for item, volume, ok in ((self.above, self.ABOVE, True), (self.below, self.BELOW, False)):
            self.assertAlmostEqual(float(torch.linalg.det(item["cell"]).abs()) / volume, 1.0, places=6)
            self.assertIs(item["volume_ok"], ok)
            self.assertIs(train_apuf.host_volume_ok(item["cell"]), ok)

    def test_batch_with_cell_just_above_threshold_is_identical_in_every_mode(self):
        """Carrying assertion: E/F/S of every frame, including V = 1.5e-12, agree to 1e-10 (float64)
        across sync / hostside / off; hostside preserves the check, it only moves where it runs."""
        batch = self.batch + [self.above]
        for item in batch:
            reference = self.efs(item, "sync")
            self.assertIsNotNone(reference[2])
            self.assertTrue(bool(torch.isfinite(reference[2]).all()))
            for guard in ("hostside", "off"):
                for a, b in zip(reference, self.efs(item, guard)):
                    torch.testing.assert_close(b, a, rtol=0.0, atol=1e-10)

    def test_cell_just_below_threshold_raises_in_sync_and_hostside(self):
        for guard in ("sync", "hostside"):
            with self.assertRaisesRegex(ValueError, "volume must be nonzero"):
                self.efs(self.below, guard)
        energy, force, stress = self.efs(self.below, "off")     # off: no check, documented as unsafe
        self.assertIsNotNone(stress)

    def test_batched_path_applies_the_same_guard(self):
        """The S3 batched call checks the near-degenerate frames exactly like the per-frame call."""
        from src.apuf_invariant import energy_force_stress_batch
        flags = [True] * 4
        for guard in ("sync", "hostside", "off"):
            energies, forces, stresses = energy_force_stress_batch(
                self.model, self.batch + [self.above], flags, create_graph=False, volume_guard=guard)
            for k, item in enumerate(self.batch + [self.above]):
                e, f, s = self.efs(item, "sync")
                torch.testing.assert_close(energies[k], e, rtol=1e-12, atol=1e-10)
                torch.testing.assert_close(forces[k], f, rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(stresses[k], s, rtol=1e-10, atol=1e-10)
        for guard in ("sync", "hostside"):
            with self.assertRaisesRegex(ValueError, "volume must be nonzero"):
                energy_force_stress_batch(self.model, self.batch + [self.below], flags,
                                          create_graph=False, volume_guard=guard)


def v072_update(model, opt, train_cache, batch_indices, args, device):
    """Verbatim body of the v0.7.2 training loop (HEAD 910f4b0), kept as the reference."""
    batch_n = len(batch_indices)
    stress_candidates = [ix for ix in batch_indices if train_cache[ix]["stress"] is not None]
    stress_selected = set(stress_candidates[:args.stress_per_batch])
    opt.zero_grad(set_to_none=True)
    batch_loss_value = torch.zeros((), device=device)
    batch_e_value = torch.zeros((), device=device)
    batch_f_value = torch.zeros((), device=device)
    batch_s_values = []
    for ix in batch_indices:
        item = train_cache[ix]
        do_stress = ix in stress_selected
        loss, le, lf, ls = train_apuf.training_sample_loss(
            model, item, do_stress, batch_n, len(stress_selected),
            args.lambda_energy, args.lambda_force, args.lambda_stress, args.stress_loss_unit)
        if ls is not None:
            batch_s_values.append(ls.detach())
        loss.backward()
        batch_loss_value = batch_loss_value + loss.detach()
        batch_e_value = batch_e_value + le.detach() / batch_n
        batch_f_value = batch_f_value + lf.detach() / batch_n
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    opt.step()
    return batch_loss_value, batch_e_value, batch_f_value, batch_s_values, grad_norm


class OptimizerUpdateRefactorTests(unittest.TestCase):
    def test_bitwise_equal_to_v072_loop(self):
        """Catches: any change of op order in the factored-out update (baseline must reproduce
        bit-for-bit). Carrying assertion: torch.equal on every parameter after 3 updates."""
        device = torch.device("cpu")
        cache = train_apuf.make_cache(li(10), device, 5.0, neighbor_skin=1e-3)
        args = train_apuf.build_arg_parser().parse_args(["--batch-size", "4", "--grad-clip", "1.0"])
        args.stress_per_batch = 3
        torch.manual_seed(11)
        a = APUFInvariant(**SMALL)
        b = copy.deepcopy(a)
        opt_a = torch.optim.AdamW(a.parameters(), lr=5e-3)
        opt_b = torch.optim.AdamW(b.parameters(), lr=5e-3)
        for batch in ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9]):
            ref = v072_update(a, opt_a, cache, batch, args, device)
            new = train_apuf.optimizer_update(b, opt_b, cache, batch, args, device)
            self.assertTrue(torch.equal(ref[0], new["loss"]))
            self.assertTrue(torch.equal(ref[4], new["grad_norm"]))
            self.assertEqual(len(ref[3]), new["stress_samples"])
        for (name, p), q in zip(a.named_parameters(), b.parameters()):
            self.assertTrue(torch.equal(p, q), name)


class TrainerFlagTests(unittest.TestCase):
    def train(self, directory, *extra):
        split = Path(directory) / "few.extxyz"
        from ase.io import write
        write(str(split), li(6), format="extxyz")
        out = Path(directory) / "m.pt"
        argv = ["train_apuf.py", "--train", str(split), "--valid", str(split), "--out", str(out),
                "--epochs", "1", "--device", "cpu", "--hidden", "8", "--rank", "2", "--batch-size", "3",
                "--max-steps-per-epoch", "6", *extra]
        with patch.object(sys, "argv", argv), patch("sys.stdout"):
            train_apuf.main()
        return train_apuf.load_checkpoint(out, "cpu"), json.loads((Path(directory) / "training_timing.json").read_text())

    def test_envelope_decay_round_trips_and_provenance_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            saved, summary = self.train(d, "--envelope-decay", "3.5", "--volume-guard", "hostside")
        self.assertEqual(saved["config"]["decay"], 3.5)
        self.assertEqual(model_from_config(saved["config"]).decay, 3.5)
        self.assertEqual(saved["provenance"]["envelope_decay_A"], 3.5)
        self.assertEqual(summary["volume_guard"], "hostside")
        self.assertTrue(set(REQUIRED_KEYS) <= set(summary["provenance"]))
        self.assertEqual(summary["structures_visited"], 6)
        self.assertGreater(summary["train_structures_per_second"], 0)

    def test_defaults_are_unchanged(self):
        d = train_apuf.build_arg_parser().parse_args([])
        self.assertEqual((d.envelope_decay, d.volume_guard, d.lambda_stress), (2.0, "sync", 0.1))
        self.assertEqual(APUFInvariant().decay, d.envelope_decay)
        legacy = dict(SMALL, cutoff=5.0, radial_scalars=True, radial_species=True, angular_quadrupole=True)
        self.assertEqual(model_from_config(legacy).decay, 2.0)   # pre-s24 checkpoints: no 'decay' key

    def test_envelope_decay_changes_energy_not_geometry(self):
        torch.manual_seed(2)
        a = APUFInvariant(**SMALL).double()
        b = APUFInvariant(**SMALL, decay=4.0).double()
        b.load_state_dict(a.state_dict())
        item = train_apuf.make_cache(li(1), torch.device("cpu"), 5.0, neighbor_skin=0.5)[0]
        kw = dict(pbc=item["pbc"], edge_index=item["edge_index"], edge_shifts=item["edge_shifts"].double())
        ea = a(item["z"], item["pos"].double(), item["cell"].double(), **kw)
        eb = b(item["z"], item["pos"].double(), item["cell"].double(), **kw)
        self.assertNotEqual(float(ea), float(eb))
        self.assertEqual((a.cutoff, a.radial_channels), (b.cutoff, b.radial_channels))


if __name__ == "__main__":
    unittest.main(verbosity=2)
