"""Stage s24 S3: the batched optimizer update (`--batch-frames`) against the per-structure loop.

The carrying test runs tools/replay_batched.py's float64 gate on the CPU: every scripted
scenario (unequal N, zero / one / all stress labels, stress_per_batch subset, mixed
periodicity, partial batch, single frame; default and engaged clip) and whole sampler
epochs, comparing per-frame E/F/S and losses, batch statistics, pre-clip gradients, the
clipped AdamW step and the Adam moments at rtol 1e-10 / atol 1e-12 (torch; GPU host).
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train_apuf
from src.apuf_invariant import APUFInvariant, energy_force_stress, energy_force_stress_batch
from tools import replay_batched

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(max_z=118, hidden=8, rank=2, radial_channels=2, angular_species_rank=2)


def replay_args(**override):
    args = replay_batched.build_parser().parse_args(["--device", "cpu", "--sampler-epochs", "2"])
    for key, value in override.items():
        setattr(args, key, value)
    return args


class ReplayGateTests(unittest.TestCase):
    def test_float64_replay_gate_passes(self):
        """Carrying assertion: batched == loop within rtol 1e-10 / atol 1e-12 on every compared
        quantity of every update, the batched path was really taken, and the clip engaged."""
        report = replay_batched.replay(replay_args(), "float64")
        self.assertTrue(report["passed"], report["failures"][:5])
        self.assertGreaterEqual(report["updates"], 2 * len(replay_batched.SCENARIOS) + 6)
        self.assertGreater(report["updates_with_clip_engaged"], 0)
        for quantity in ("frame_energy", "frame_force", "frame_stress", "frame_loss", "frame_ls",
                         "batch_loss", "grad_pre_clip", "param_after_step", "adam_exp_avg_sq"):
            self.assertGreater(report["batched_vs_loop"][quantity]["count"], 0, quantity)

    def test_every_volume_guard_passes(self):
        for guard in ("sync", "off"):
            report = replay_batched.replay(replay_args(volume_guard=guard), "float64", max_updates=8)
            self.assertTrue(report["passed"], (guard, report["failures"][:3]))

    def test_float32_replay_reports_floor(self):
        report = replay_batched.replay(replay_args(), "float32", max_updates=4)
        self.assertFalse(report["gated"])
        self.assertIn("loop_vs_loop_floor", report)
        self.assertEqual(report["loop_vs_loop_floor"]["frame_energy"]["max_abs"], 0.0)  # CPU is deterministic


class FixtureCoverageTests(unittest.TestCase):
    def test_fixture_covers_the_brief(self):
        structures = replay_batched.fixture_structures(ROOT / "examples" / "Li.xyz")
        sizes = {len(a) for a in structures.values()}
        self.assertTrue({9, 13, 32, 64} <= sizes)                   # unequal N
        pbcs = {tuple(bool(x) for x in a.pbc) for a in structures.values()}
        self.assertTrue({(True, True, True), (True, True, False), (False, False, False)} <= pbcs)
        cache = train_apuf.make_cache(list(structures.values()), torch.device("cpu"), 5.0, neighbor_skin=1e-3)
        labelled = sum(item["stress"] is not None for item in cache)
        self.assertTrue(0 < labelled < len(cache))
        names = {n for _, frames, _ in replay_batched.SCENARIOS for n in frames}
        self.assertTrue(names <= set(structures))
        self.assertIn(3, {len(frames) for _, frames, _ in replay_batched.SCENARIOS})   # partial batch


class PathSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase.io import read
        cls.frames = read(str(ROOT / "examples" / "Li.xyz"), index=":5")
        cls.cache = train_apuf.make_cache(cls.frames, torch.device("cpu"), 5.0, neighbor_skin=1e-3)

    def update(self, model, args, cache, batch, trace=None):
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        out = train_apuf.optimizer_update(model, opt, cache, batch, args, torch.device("cpu"), trace=trace)
        return out, [p.detach().clone() for p in model.parameters()]

    def test_flags_default_to_the_loop(self):
        parse = train_apuf.build_arg_parser().parse_args
        self.assertFalse(parse([]).batch_frames)
        self.assertTrue(parse(["--batch-frames"]).batch_frames)
        self.assertFalse(parse(["--batch-frames", "--no-batch-frames"]).batch_frames)

    def test_no_batch_frames_is_the_loop_bitwise_and_trace_changes_nothing(self):
        torch.manual_seed(3)
        model = APUFInvariant(**SMALL)
        args = train_apuf.build_arg_parser().parse_args(["--no-batch-frames", "--grad-clip", "1.0"])
        plain = self.update(copy.deepcopy(model), args, self.cache, [0, 1, 2])
        trace = {}
        traced = self.update(copy.deepcopy(model), args, self.cache, [0, 1, 2], trace)
        self.assertFalse(trace["batched"])
        self.assertTrue(torch.equal(plain[0]["loss"], traced[0]["loss"]))
        for p, q in zip(plain[1], traced[1]):
            self.assertTrue(torch.equal(p, q))

    def test_dense_backend_falls_back_to_the_loop(self):
        dense = train_apuf.make_cache(self.frames[:2], torch.device("cpu"), 5.0, neighbor_backend="dense")
        args = train_apuf.build_arg_parser().parse_args(["--batch-frames"])
        trace = {}
        self.update(APUFInvariant(**SMALL), args, dense, [0, 1], trace)
        self.assertFalse(trace["batched"])

    def test_both_paths_agree_on_the_same_batch(self):
        """Both flags on one batch from one state (float64): same loss, grads and step."""
        torch.manual_seed(4)
        model = APUFInvariant(**SMALL).double()
        cache = replay_batched.cache_as(self.cache, torch.float64)
        results = {}
        for flag in ("--no-batch-frames", "--batch-frames"):
            args = train_apuf.build_arg_parser().parse_args([flag, "--grad-clip", "1e-3"])
            trace = {}
            results[flag] = self.update(copy.deepcopy(model), args, cache, [4, 0, 2, 1], trace) + (trace,)
        loop, batched = results["--no-batch-frames"], results["--batch-frames"]
        self.assertTrue(batched[2]["batched"])
        torch.testing.assert_close(batched[0]["loss"], loop[0]["loss"], rtol=1e-10, atol=1e-12)
        for g, h in zip(batched[2]["grad_pre_clip"], loop[2]["grad_pre_clip"]):
            torch.testing.assert_close(g, h, rtol=1e-10, atol=1e-12)
        for p, q in zip(batched[1], loop[1]):
            torch.testing.assert_close(p, q, rtol=1e-10, atol=1e-12)

    def test_batch_function_matches_single_frame_calls(self):
        torch.manual_seed(6)
        model = APUFInvariant(**SMALL).double()
        cache = replay_batched.cache_as(self.cache, torch.float64)
        flags = [True, False, True, True, False]
        energies, forces, stresses = energy_force_stress_batch(model, cache, flags, create_graph=False)
        for k, item in enumerate(cache):
            e, f, s = energy_force_stress(model, item["z"], item["pos"], item["cell"], create_graph=False,
                                          pbc=item["pbc"], compute_stress=flags[k], edge_index=item["edge_index"],
                                          edge_shifts=item["edge_shifts"])
            torch.testing.assert_close(energies[k], e, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(forces[k], f, rtol=1e-10, atol=1e-12)
            if s is None:
                self.assertIsNone(stresses[k])
            else:
                torch.testing.assert_close(stresses[k], s, rtol=1e-10, atol=1e-12)


class TrainerTests(unittest.TestCase):
    def test_trainer_runs_with_batch_frames_and_records_it(self):
        import json
        from ase.io import read, write
        with tempfile.TemporaryDirectory() as d:
            split = Path(d) / "few.extxyz"
            write(str(split), read(str(ROOT / "examples" / "Li.xyz"), index=":6"), format="extxyz")
            argv = ["train_apuf.py", "--train", str(split), "--valid", str(split), "--out", str(Path(d) / "m.pt"),
                    "--epochs", "1", "--device", "cpu", "--hidden", "8", "--rank", "2", "--batch-size", "3",
                    "--max-steps-per-epoch", "6", "--batch-frames", "--volume-guard", "hostside",
                    "--cache-dir", str(Path(d) / "cache")]
            with patch.object(sys, "argv", argv), patch("sys.stdout"):
                train_apuf.main()
            summary = json.loads((Path(d) / "training_timing.json").read_text())
        self.assertTrue(summary["batch_frames"])
        self.assertTrue(summary["tensor_cache"]["train"]["enabled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
