#!/usr/bin/env python3
"""Throughput and phase attribution of one optimizer update, APUF vs MatterSim (stage s24 I2).

All numbers are structures/s on the *same ordered frame ids*: `order` writes the update
sequence once (train_apuf.CoverageShuffle, the sampler every harness uses) and both
models replay it. "step" is never used as a unit here (s24 F4).

  order     ordered frame ids per update + natoms per frame (pure standard library).
  apuf      replay the order through train_apuf.optimizer_update (the real update).
            --mode throughput: wall time of N updates, sync at both ends, --repeats
            repeats per --volume-guard value, interleaved (A B C A B C …) from identical
            initial weights and optimizer state; structures/s and atoms/s.
            --mode phases: per-phase host dispatch time, CUDA-event span and
            torch.profiler kernel time for energy_forward, force_derivative,
            stress_derivative, loss_backward, clip_and_optimizer; plus validation.
  mattersim the same order through MatterSim's own update sequence (Potential.forward,
            loss_calc, backward, clip_grad_norm_(1.0), optimizer.step, ema.update — the
            body of Potential.train_one_epoch, called step by step so it can be timed).
            Phases: graph_prep (collate + H2D + batch_to_dict), energy_forward,
            force_stress_derivative (one autograd call in MatterSim), loss,
            loss_backward, clip_and_optimizer; plus validation.
  ratio     paired APUF/MatterSim structures/s ratio from two throughput reports on the
            same order file, with a t-interval over repeat pairs (pure standard library).

GPU-busy: the profiler's kernel time per phase (record_function ranges "phase::<name>")
and in total; `unattributed_kernel_ms` is kernel time outside every phase range (e.g.
autograd-engine-thread kernels if the profiler does not nest them under the caller's range).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APUF_PHASES = ("energy_forward", "force_derivative", "stress_derivative", "loss_backward",
               "clip_and_optimizer")
# s24 S3 batched update: one autograd call yields forces and the strain gradient together;
# "stress_derivative" is then only the volume guard and the (1/V) sym(...) epilogue.
APUF_BATCHED_PHASES = ("energy_forward", "force_stress_derivative", "stress_derivative", "loss_backward",
                       "clip_and_optimizer")
MATTERSIM_PHASES = ("graph_prep", "forward_total", "force_stress_derivative", "loss", "loss_backward",
                    "clip_and_optimizer")
# Two-sided 95 % Student t quantiles, df = 1 … 30.
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
       2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
       2.052, 2.048, 2.045, 2.042]


# ------------------------------------------------------------------ order (pure)

def extxyz_natoms(path, report=None):
    """Atom count of every complete frame in an extxyz file, without ASE.

    A truncated *trailing* frame is dropped, as ASE's reader drops it (the trainer's
    frame indices come from ASE); `report`, if a dict, records that it happened."""
    counts = []
    with open(path, encoding="utf-8") as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line.split()[0])
            body = [stream.readline() for _ in range(n + 1)]
            if not body[-1]:
                if report is not None:
                    report["truncated_trailing_frame_dropped"] = True
                break
            counts.append(n)
    return counts


def epoch_batches(n_train, structures_per_epoch, batch, seed, epochs):
    """Batches exactly as train_apuf.main / the comparator harnesses draw them:
    per epoch `structures_per_epoch` frames from CoverageShuffle (or a seeded full shuffle
    when that equals the split), cut into consecutive batches; the last batch of an
    epoch may be partial."""
    import random
    sampler = _CoverageShuffle(n_train, seed)
    steps = min(n_train, structures_per_epoch) if structures_per_epoch else n_train
    for epoch in range(1, epochs + 1):
        if steps == n_train:
            indices = list(range(n_train))
            random.Random(seed + epoch).shuffle(indices)
        else:
            indices = sampler.take(steps)
        for start in range(0, len(indices), batch):
            yield indices[start:start + batch]


def make_order(train_path, updates, batch, seed, structures_per_epoch=1500):
    """The first `updates` optimizer batches of the training sampler, as train.extxyz indices."""
    parse = {"truncated_trailing_frame_dropped": False}
    natoms = extxyz_natoms(train_path, parse)
    plan = []
    epochs = 1
    while len(plan) < updates:
        plan = list(epoch_batches(len(natoms), structures_per_epoch, batch, seed, epochs))[:updates]
        epochs += 1
    indices = [i for b in plan for i in b]
    sizes = [natoms[i] for i in indices]
    hist = {}
    for n in sizes:
        hist[str(n)] = hist.get(str(n), 0) + 1
    return {"train": str(train_path), "train_sha256": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
            "train_frames": len(natoms), "seed": seed, "batch": batch, "updates": plan,
            "natoms": {str(i): natoms[i] for i in sorted(set(indices))},
            "frames_total": len(indices), "atoms_total": sum(sizes),
            "frame_size_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
            "structures_per_epoch": structures_per_epoch, **parse,
            "sampler": "train_apuf epoch sampling: CoverageShuffle(train_frames, seed).take(structures_per_epoch) "
                       "per epoch, consecutive batches (last batch of an epoch may be partial)"}


class _CoverageShuffle:
    """Byte-for-byte copy of train_apuf.CoverageShuffle (kept here so `order` needs no numpy/torch).
    tests/test_profile_step.py checks the two produce identical sequences when torch is present."""
    def __init__(self, n, seed):
        import random
        self.n = n
        self.rng = random.Random(seed)
        self.order = list(range(n))
        self.rng.shuffle(self.order)
        self.cursor = 0
        self.cycles = 0

    def take(self, count):
        if count <= 0 or count > self.n:
            count = self.n
        result = []
        while len(result) < count:
            remaining = self.n - self.cursor
            take = min(count - len(result), remaining)
            result.extend(self.order[self.cursor:self.cursor + take])
            self.cursor += take
            if self.cursor >= self.n:
                self.order = list(range(self.n))
                self.rng.shuffle(self.order)
                self.cursor = 0
                self.cycles += 1
        self.rng.shuffle(result)
        return result


def order_digest(order):
    return hashlib.sha256(json.dumps(order["updates"]).encode()).hexdigest()


# ------------------------------------------------------------------ ratio (pure)

def t_interval(values):
    n = len(values)
    mean = statistics.mean(values)
    if n < 2:
        return {"n": n, "mean": mean, "ci95": None}
    half = T95[min(n - 1, len(T95)) - 1] * statistics.stdev(values) / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": statistics.stdev(values), "ci95": [mean - half, mean + half]}


def paired_ratio(apuf, mattersim, apuf_guard=None):
    if apuf["order_sha256"] != mattersim["order_sha256"]:
        raise ValueError("reports were measured on different frame orders")
    runs = apuf["throughput"]
    guard = apuf_guard or next(iter(runs))
    a = [r["structures_per_second"] for r in runs[guard]["repeats"]]
    m = [r["structures_per_second"] for r in mattersim["throughput"]["native"]["repeats"]]
    k = min(len(a), len(m))
    ratios = [a[i] / m[i] for i in range(k)]
    out = {"apuf_volume_guard": guard, "pairs": k, "apuf_structures_per_second": a[:k],
           "mattersim_structures_per_second": m[:k], "ratios_apuf_over_mattersim": ratios,
           "ratio": t_interval(ratios),
           "atoms_per_second": {"apuf": [r["atoms_per_second"] for r in runs[guard]["repeats"]][:k],
                                "mattersim": [r["atoms_per_second"] for r in
                                              mattersim["throughput"]["native"]["repeats"]][:k]},
           "criterion": "efficiency fixed ⇔ 95 % CI lower bound of the ratio ≥ 1.0 "
                        "(plan v2 §4; ≥ 3 repeats × 3 seeds pooled before closing)"}
    out["meets_efficiency_criterion"] = (out["ratio"]["ci95"] is not None and out["ratio"]["ci95"][0] >= 1.0)
    return out


# ------------------------------------------------------------------ timing helpers (torch)

class PhaseRecorder:
    """Context-manager factory: host dispatch time, CUDA-event span, profiler range per phase."""

    def __init__(self, torch, device, names):
        self.torch, self.device = torch, device
        self.host = {n: 0.0 for n in names}
        self.calls = {n: 0 for n in names}
        self.events = []

    @contextmanager
    def __call__(self, name):
        torch = self.torch
        cuda = self.device.type == "cuda"
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        with torch.profiler.record_function("phase::" + name):
            if cuda:
                start.record()
            yield
            if cuda:
                end.record()
        self.host[name] = self.host.get(name, 0.0) + time.perf_counter() - t0
        self.calls[name] = self.calls.get(name, 0) + 1
        if cuda:
            self.events.append((name, start, end))

    def spans_ms(self):
        spans = {}
        for name, start, end in self.events:
            spans[name] = spans.get(name, 0.0) + start.elapsed_time(end)
        return spans


def _kernel_ms(prof, names):
    """Kernel (device) time per phase range and in total, from torch.profiler key averages."""
    def device_ms(evt, self_only):
        for attr in (("self_device_time_total", "self_cuda_time_total") if self_only
                     else ("device_time_total", "cuda_time_total")):
            if hasattr(evt, attr):
                return getattr(evt, attr) / 1000.0
        return 0.0
    averages = prof.key_averages()
    per_phase = {n: 0.0 for n in names}
    total = 0.0
    for evt in averages:
        if evt.key.startswith("phase::"):
            name = evt.key[len("phase::"):]
            per_phase[name] = per_phase.get(name, 0.0) + device_ms(evt, False)
        else:
            total += device_ms(evt, True)
    return per_phase, total


def _sync(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mb(torch, device):
    return torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else None


def _phase_report(recorder, prof, names, updates, wall, frames, atoms):
    kernel, kernel_total = _kernel_ms(prof, names) if prof is not None else ({}, None)
    spans = recorder.spans_ms()
    phases = {}
    for n in names:
        phases[n] = {"calls": recorder.calls.get(n, 0),
                     "host_dispatch_ms_per_update": 1000.0 * recorder.host.get(n, 0.0) / updates,
                     "cuda_event_span_ms_per_update": spans.get(n, 0.0) / updates if spans else None,
                     "kernel_ms_per_update": kernel.get(n, 0.0) / updates if kernel else None}
        span = phases[n]["cuda_event_span_ms_per_update"]
        k = phases[n]["kernel_ms_per_update"]
        phases[n]["gpu_busy_fraction_of_span"] = (k / span) if span and k is not None else None
    attributed = sum(kernel.values()) if kernel else None
    return {"updates": updates, "wall_ms_per_update": 1000.0 * wall / updates,
            "structures_per_second": frames / wall, "atoms_per_second": atoms / wall,
            "kernel_ms_per_update_total": None if kernel_total is None else kernel_total / updates,
            "gpu_busy_fraction_of_wall": None if kernel_total is None else kernel_total / (1000.0 * wall),
            "unattributed_kernel_ms_per_update": None if kernel_total is None
            else (kernel_total - attributed) / updates,
            "phases": phases,
            "notes": ["host_dispatch: CPU time inside the phase, no synchronisation",
                      "cuda_event_span: GPU timeline between the phase's start and end markers; "
                      "includes GPU idle time inside the phase",
                      "kernel_ms: profiler device time of kernels under the phase's range"]}


# ------------------------------------------------------------------ APUF

def _apuf_setup(args, order):
    import copy
    import torch
    import train_apuf
    from src.apuf_invariant import APUFInvariant, model_from_config
    from src.data_pipeline import load_ase_atoms
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, _ = load_ase_atoms(order["train"])
    used = sorted({i for b in order["updates"] for i in b})
    timings = {}
    t0 = time.perf_counter()
    cache = train_apuf.make_cache([train[i] for i in used], device, args.cutoff,
                                  neighbor_skin=train_apuf.TRAINING_NEIGHBOR_SKIN, timings=timings)
    cache_seconds = time.perf_counter() - t0
    position = {ix: k for k, ix in enumerate(used)}
    plan = [[position[i] for i in b] for b in order["updates"]]
    torch.manual_seed(args.seed)
    if args.ckpt:
        saved = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = model_from_config(saved["config"])
        model.load_state_dict(saved["state_dict"])
        model = model.to(device=device, dtype=torch.float32)
    else:
        model = APUFInvariant(max_z=118, hidden=args.hidden, rank=args.rank, cutoff=args.cutoff,
                              decay=args.envelope_decay).to(device=device, dtype=torch.float32)
        train_apuf.fit_elemental_reference(model, train, device)
    initial = copy.deepcopy(model.state_dict())
    defaults = train_apuf.build_arg_parser().parse_args([])
    targs = argparse.Namespace(**vars(defaults))
    targs.batch_size = order["batch"]
    targs.stress_per_batch = order["batch"]
    targs.grad_clip = args.grad_clip
    targs.lambda_stress = args.lambda_stress
    targs.stress_loss_unit = "GPa"
    return torch, train_apuf, device, cache, plan, model, initial, targs, \
        {"cache_seconds": cache_seconds, "cache_phase_seconds": timings, "frames_cached": len(used)}


def run_apuf(args, order):
    torch, train_apuf, device, cache, plan, model, initial, targs, prep = _apuf_setup(args, order)
    frames = sum(len(b) for b in plan[args.warmup:])
    atoms = sum(cache[k]["natoms"] for b in plan[args.warmup:] for k in b)
    updates = len(plan) - args.warmup
    if updates < 1:
        raise SystemExit("order has no updates after --warmup")

    def fresh():
        model.load_state_dict(initial)
        return torch.optim.AdamW(model.parameters(), lr=targs.lr)

    report = {"model": "apuf", "device": str(device), "order_sha256": order_digest(order),
              "updates_timed": updates, "warmup": args.warmup, "frames_timed": frames, "atoms_timed": atoms,
              "frame_size_histogram": order["frame_size_histogram"], "graph_and_tensor_prep": {
                  **prep, "per_update_seconds": 0.0,
                  "note": "APUF builds graphs and tensors once (make_cache); the update reads the cache"},
              "loss": {"lambda_stress": targs.lambda_stress, "stress_loss_unit": "GPa",
                       "stress_per_batch": targs.stress_per_batch, "grad_clip": targs.grad_clip}}
    if args.mode == "throughput":
        paths = args.frame_path
        arms = [(g, fp) for g in args.volume_guard for fp in paths]

        def arm_name(guard, path):
            return guard if paths == ["loop"] else f"{guard}+{path}"

        runs = {arm_name(g, fp): {"repeats": [], "volume_guard": g, "frame_path": fp} for g, fp in arms}
        for r in range(args.repeats):
            for guard, path in arms:
                targs.volume_guard = guard
                targs.batch_frames = path == "batched"
                opt = fresh()
                for b in plan[:args.warmup]:
                    train_apuf.optimizer_update(model, opt, cache, b, targs, device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _sync(torch, device)
                t0 = time.perf_counter()
                for b in plan[args.warmup:]:
                    train_apuf.optimizer_update(model, opt, cache, b, targs, device)
                _sync(torch, device)
                wall = time.perf_counter() - t0
                runs[arm_name(guard, path)]["repeats"].append({"repeat": r, "wall_seconds": wall,
                                               "structures_per_second": frames / wall,
                                               "atoms_per_second": atoms / wall,
                                               "peak_memory_mb": _peak_mb(torch, device)})
        for guard, data in runs.items():
            values = [x["structures_per_second"] for x in data["repeats"]]
            data["median_structures_per_second"] = statistics.median(values)
        report["throughput"] = runs
        report["interleaving"] = "repeat-major: for each repeat, every (guard, frame path) once, fresh state each"
        return report
    targs.volume_guard = args.volume_guard[0]
    targs.batch_frames = args.frame_path[0] == "batched"
    opt = fresh()
    for b in plan[:args.warmup]:
        train_apuf.optimizer_update(model, opt, cache, b, targs, device)
    phase_names = APUF_BATCHED_PHASES if targs.batch_frames else APUF_PHASES
    recorder = PhaseRecorder(torch, device, phase_names)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    _sync(torch, device)
    with torch.profiler.profile(activities=activities) as prof:
        t0 = time.perf_counter()
        for b in plan[args.warmup:]:
            train_apuf.optimizer_update(model, opt, cache, b, targs, device, phase=recorder)
        _sync(torch, device)
        wall = time.perf_counter() - t0
    report["volume_guard"] = targs.volume_guard
    report["frame_path"] = args.frame_path[0]
    report["phases"] = _phase_report(recorder, prof, phase_names, updates, wall, frames, atoms)
    report["validation"] = _apuf_validation(args, torch, train_apuf, device, model)
    return report


def _apuf_validation(args, torch, train_apuf, device, model):
    if not args.valid:
        return None
    from src.data_pipeline import load_ase_atoms
    valid, _ = load_ase_atoms(args.valid)
    cache = train_apuf.make_cache(valid, device, model.cutoff, neighbor_skin=train_apuf.TRAINING_NEIGHBOR_SKIN)
    train_apuf.evaluate(model, cache, device)
    _sync(torch, device)
    t0 = time.perf_counter()
    train_apuf.evaluate(model, cache, device)
    _sync(torch, device)
    wall = time.perf_counter() - t0
    return {"frames": len(valid), "wall_seconds": wall, "structures_per_second": len(valid) / wall}


# ------------------------------------------------------------------ MatterSim

def run_mattersim(args, order):
    import random
    import numpy as np
    import torch
    from torch_geometric.data import Batch
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import compare_mattersim_scratch as harness
    m, why = harness._import_stack()
    if m is None:
        raise SystemExit(f"mattersim unavailable: {why}")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hargs = harness.parse_args(["--train", order["train"], "--valid", args.valid or order["train"],
                                "--test", order["train"], "--batch-size", str(order["batch"]),
                                "--seed", str(args.seed), "--lr", str(args.lr),
                                "--stress-loss-ratio", str(args.lambda_stress)])
    t0 = time.perf_counter()
    tr = harness.load_labelled(order["train"], m)
    g_tr = harness.graphs_for(*tr, hargs, m)
    convert_seconds = time.perf_counter() - t0
    plan = order["updates"]
    frames = sum(len(b) for b in plan[args.warmup:])
    atoms = sum(len(tr[0][i]) for b in plan[args.warmup:] for i in b)
    updates = len(plan) - args.warmup
    loss = torch.nn.MSELoss()

    def fresh():
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        model = m["M3Gnet"](num_blocks=hargs.num_blocks, units=hargs.units, max_l=hargs.max_l,
                            max_n=hargs.max_n, cutoff=hargs.cutoff, threebody_cutoff=hargs.threebody_cutoff,
                            device=str(device))
        model.set_normalizer(m["AtomScaling"](atoms=tr[0], total_energy=tr[1], forces=tr[2], verbose=False,
                                              max_z=model.max_z, scale_key=None,
                                              shift_key="per_species_energy_mean_linear_reg",
                                              device=str(device)))
        return m["Potential"](model, optimizer=None, scheduler="StepLR", device=str(device), lr=hargs.lr)

    def update(potential, indices, span):
        with span("graph_prep"):
            batch = Batch.from_data_list([g_tr[i] for i in indices]).to(device)
            inp = m["batch_to_dict"](batch, device=str(device))
        with span("forward_total"):
            result = potential.forward(inp, include_forces=True, include_stresses=True)
        with span("loss"):
            loss_ = potential.loss_calc(batch, result, loss, True, True, True,
                                        hargs.force_loss_ratio, hargs.stress_loss_ratio)[0]
        with span("loss_backward"):
            potential.optimizer.zero_grad()
            loss_.backward()
        with span("clip_and_optimizer"):
            torch.nn.utils.clip_grad_norm_(potential.model.parameters(), 1.0, norm_type=2)
            potential.optimizer.step()
            potential.ema.update()

    def no_span(name):
        from contextlib import nullcontext
        return nullcontext()

    report = {"model": "mattersim", "device": str(device), "order_sha256": order_digest(order),
              "updates_timed": updates, "warmup": args.warmup, "frames_timed": frames, "atoms_timed": atoms,
              "frame_size_histogram": order["frame_size_histogram"],
              "graph_and_tensor_prep": {"one_off_graph_conversion_seconds": convert_seconds,
                                        "note": "per-update collation/H2D is the graph_prep phase"},
              "update_sequence": "Potential.train_one_epoch body: forward, loss_calc, zero_grad, backward, "
                                 "clip_grad_norm_(1.0), optimizer.step, ema.update",
              "loss": {"stress_loss_ratio": hargs.stress_loss_ratio, "force_loss_ratio": hargs.force_loss_ratio}}
    if args.mode == "throughput":
        runs = {"native": {"repeats": []}}
        for r in range(args.repeats):
            potential = fresh()
            potential.model.train()
            for b in plan[:args.warmup]:
                update(potential, b, no_span)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync(torch, device)
            t0 = time.perf_counter()
            for b in plan[args.warmup:]:
                update(potential, b, no_span)
            _sync(torch, device)
            wall = time.perf_counter() - t0
            runs["native"]["repeats"].append({"repeat": r, "wall_seconds": wall,
                                              "structures_per_second": frames / wall,
                                              "atoms_per_second": atoms / wall,
                                              "peak_memory_mb": _peak_mb(torch, device)})
        runs["native"]["median_structures_per_second"] = statistics.median(
            x["structures_per_second"] for x in runs["native"]["repeats"])
        report["throughput"] = runs
        return report
    potential = fresh()
    potential.model.train()
    for b in plan[:args.warmup]:
        update(potential, b, no_span)
    recorder = PhaseRecorder(torch, device, MATTERSIM_PHASES)
    real_grad = torch.autograd.grad

    def timed_grad(*a, **k):  # MatterSim computes forces and stress in one autograd.grad call
        with recorder("force_stress_derivative"):
            return real_grad(*a, **k)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    _sync(torch, device)
    torch.autograd.grad = timed_grad
    try:
        with torch.profiler.profile(activities=activities) as prof:
            t0 = time.perf_counter()
            for b in plan[args.warmup:]:
                update(potential, b, recorder)
            _sync(torch, device)
            wall = time.perf_counter() - t0
    finally:
        torch.autograd.grad = real_grad
    phases = _phase_report(recorder, prof, MATTERSIM_PHASES, updates, wall, frames, atoms)
    total, deriv = phases["phases"]["forward_total"], phases["phases"]["force_stress_derivative"]
    phases["phases"]["energy_forward (forward_total − derivative)"] = {
        k: (total[k] - deriv[k]) if isinstance(total[k], float) and isinstance(deriv[k], float) else None
        for k in ("host_dispatch_ms_per_update", "cuda_event_span_ms_per_update", "kernel_ms_per_update")}
    report["phases"] = phases
    if args.valid:
        va = harness.load_labelled(args.valid, m)
        g_va = harness.graphs_for(*va, hargs, m)
        loader = m["DataLoader"](g_va, batch_size=order["batch"], shuffle=False)
        potential.model.eval()

        def validate():
            with potential.ema.average_parameters():
                for batch in loader:
                    batch = batch.to(device)
                    potential.forward(m["batch_to_dict"](batch, device=str(device)),
                                      include_forces=True, include_stresses=True)
        validate()
        _sync(torch, device)
        t0 = time.perf_counter()
        validate()
        _sync(torch, device)
        wall = time.perf_counter() - t0
        report["validation"] = {"frames": len(g_va), "wall_seconds": wall,
                                "structures_per_second": len(g_va) / wall}
    return report


# ------------------------------------------------------------------ CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("order")
    p.add_argument("--train", required=True)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--structures-per-epoch", type=int, default=1500,
                   help="train_apuf.py --max-steps-per-epoch (structures, not updates)")
    p.add_argument("--out", required=True)
    for name in ("apuf", "mattersim"):
        p = sub.add_parser(name)
        p.add_argument("--order", required=True)
        p.add_argument("--valid", default=None, help="validation extxyz for the validation timing")
        p.add_argument("--mode", choices=["throughput", "phases"], default="throughput")
        p.add_argument("--warmup", type=int, default=10)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--device", default="cuda")
        p.add_argument("--lambda-stress", type=float, default=0.1)
        p.add_argument("--json-out", required=True)
        if name == "apuf":
            p.add_argument("--volume-guard", nargs="+", choices=["sync", "hostside", "off"], default=["sync"])
            p.add_argument("--frame-path", nargs="+", choices=["loop", "batched"], default=["loop"],
                           help="per-structure loop (v0.7.2) and/or the s24 S3 batched update; "
                                "throughput interleaves every (guard, path) arm")
            p.add_argument("--ckpt", default=None, help="start from these weights instead of a seeded init")
            p.add_argument("--hidden", type=int, default=64)
            p.add_argument("--rank", type=int, default=8)
            p.add_argument("--cutoff", type=float, default=5.0)
            p.add_argument("--envelope-decay", type=float, default=2.0)
            p.add_argument("--grad-clip", type=float, default=1.0)
        else:
            p.add_argument("--lr", type=float, default=5e-4)
    p = sub.add_parser("ratio")
    p.add_argument("--apuf", required=True)
    p.add_argument("--mattersim", required=True)
    p.add_argument("--volume-guard", default=None)
    p.add_argument("--json-out", required=True)
    return ap


def main(argv=None):
    from tools.provenance import run_provenance
    args = build_parser().parse_args(argv)
    if args.command == "order":
        report = make_order(args.train, args.updates, args.batch, args.seed, args.structures_per_epoch)
        report["order_sha256"] = order_digest(report)
        out = args.out
    elif args.command == "ratio":
        report = paired_ratio(json.loads(Path(args.apuf).read_text(encoding="utf-8")),
                              json.loads(Path(args.mattersim).read_text(encoding="utf-8")), args.volume_guard)
        out = args.json_out
    else:
        order = json.loads(Path(args.order).read_text(encoding="utf-8"))
        report = (run_apuf if args.command == "apuf" else run_mattersim)(args, order)
        report["mode"] = args.mode
        out = args.json_out
    report["provenance"] = run_provenance(device=report.get("device"), argv=argv)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("updates", "natoms")}, indent=2)[:4000])
    return report


if __name__ == "__main__":
    main()
