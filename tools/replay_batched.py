#!/usr/bin/env python3
"""Replay gate for the batched optimizer update (stage s24 S3, `--batch-frames`).

Every update is run twice from the *same* weights and optimizer state: once through the
v0.7.2 per-structure loop (train_apuf.optimizer_update with batch_frames False, the
reference) and once through the batched path (batch_frames True). Compared, per update:

  * per-frame energy, forces, stress (None must match None), per-frame loss and its
    energy / force / stress terms;
  * the batch statistics optimizer_update returns (loss, energy, force, stress values,
    pre-clip norm, stress sample count);
  * the accumulated gradient before clipping, every parameter;
  * one clipped optimizer step: the parameters and AdamW moments after opt.step().

The trajectory continues from the loop's post-step state, so every comparison starts from
identical state. Coverage:

  scenarios  scripted batches: unequal N (32 / 64 / 13 atoms), zero / one / all stress labels,
             stress_per_batch subset, mixed periodicity (TTT bulk, TTF slab, FFF cluster with
             and without a stress label), a partial batch of 3, a single frame; each with the
             default clip (10.0) and a tight clip (1e-3) so the clip is engaged;
  sampler    whole epochs in the trainer's order (train_apuf.CoverageShuffle, the same
             branch main() takes for --max-steps-per-epoch < train size) with a partial final
             batch.

float64 is the gate: |a - b| <= atol + rtol |b| elementwise with rtol 1e-10, atol 1e-12.
The two paths sum the same terms in a different order (index_add over frames vs one sum per
frame; batched vs per-frame GEMMs), so bitwise equality is not expected; agreement at the
1e-15 relative level is.

float32 is reported, not gated: the same comparison plus the loop-vs-loop floor (the loop
run twice from the same state; nonzero on CUDA where index_add uses atomics). Parameter
elements whose step differs by more than 1 % of lr are listed with |g| / max|g| of their
gradient, because Adam's first step normalises g / sqrt(v), so a near-zero gradient
component whose rounding differs can move by up to 2 lr.

  python tools/replay_batched.py --device cuda --json-out results/s24/replay_batched.json

Needs torch and ASE (GPU host). Exit status 1 if the float64 gate fails.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

FLOAT64_RTOL, FLOAT64_ATOL = 1e-10, 1e-12
FLOAT32_RTOL, FLOAT32_ATOL_SCALE = 1e-3, 1e-5   # report thresholds, declared before any run
PARAM_FLAG_FRACTION_OF_LR = 0.01
TIGHT_CLIP = 1e-3

SCENARIOS = (
    ("all_stress_unequal_N", ("bulk0", "bulk_x2", "bulk_13", "bulk1"), None),
    ("one_stress_label", ("nostress3", "bulk2", "nostress4", "cluster"), None),
    ("zero_stress_labels", ("nostress3", "nostress4", "nostress5", "cluster"), None),
    ("mixed_periodicity", ("slab_TTF", "cluster", "bulk3", "cluster_stress_label"), None),
    ("stress_per_batch_1", ("bulk4", "bulk5", "bulk_x2", "bulk0"), 1),
    ("partial_final_batch_3", ("bulk6", "bulk_13", "slab_TTF"), None),
    ("single_frame", ("bulk7",), None),
)


# ------------------------------------------------------------------ fixtures

def fixture_structures(path):
    """Named labelled ase.Atoms built from the first 8 frames of `path` (examples/Li.xyz)."""
    import numpy as np
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read
    base = read(str(path), index="0:8")

    def labelled(atoms, energy, forces, stress):
        atoms = atoms.copy()
        kwargs = {"energy": float(energy), "forces": np.asarray(forces, dtype=float)}
        if stress is not None:
            kwargs["stress"] = np.asarray(stress, dtype=float)
        atoms.calc = SinglePointCalculator(atoms, **kwargs)
        return atoms

    def labels(atoms):
        return atoms.get_potential_energy(), atoms.get_forces(apply_constraint=False), atoms.get_stress()

    out = {}
    for k, atoms in enumerate(base):
        out[f"bulk{k}"] = labelled(atoms, *labels(atoms))
    e, f, s = labels(base[0])
    out["bulk_x2"] = labelled(base[0].repeat((2, 1, 1)), 2 * e, np.tile(f, (2, 1)), s)
    out["bulk_13"] = labelled(base[0][:13], e * 13 / len(base[0]), f[:13], s)
    e, f, s = labels(base[1])
    slab = base[1].copy()
    slab.pbc = (True, True, False)
    out["slab_TTF"] = labelled(slab, e, f, s)
    e, f, s = labels(base[2])
    cluster = base[2][:9].copy()
    cluster.pbc = False
    cluster.cell = np.zeros((3, 3))
    out["cluster"] = labelled(cluster, e * 9 / len(base[2]), f[:9], None)
    out["cluster_stress_label"] = labelled(cluster, e * 9 / len(base[2]), f[:9], s)
    for k in (3, 4, 5):
        e, f, _ = labels(base[k])
        out[f"nostress{k}"] = labelled(base[k], e, f, None)
    return out


def cache_as(cache, dtype):
    """Copy of a make_cache list with every floating tensor cast to dtype."""
    out = []
    for item in cache:
        new = dict(item)
        for key, value in item.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                new[key] = value.to(dtype)
        out.append(new)
    return out


# ------------------------------------------------------------------ comparison

class Comparator:
    def __init__(self, torch, rtol, atol, atol_scale=0.0):
        self.torch, self.rtol, self.atol, self.atol_scale = torch, rtol, atol, atol_scale
        self.worst = {}
        self.failures = []

    def __call__(self, name, a, b, where):
        torch = self.torch
        if a is None or b is None:
            if (a is None) != (b is None):
                self.failures.append({"quantity": name, "where": where, "reason": "None vs tensor"})
            return
        a = torch.as_tensor(a).detach().double().cpu()
        b = torch.as_tensor(b).detach().double().cpu()
        if a.shape != b.shape:
            self.failures.append({"quantity": name, "where": where, "reason": f"shape {tuple(a.shape)} vs {tuple(b.shape)}"})
            return
        if a.numel() == 0:
            return
        d = (a - b).abs()
        scale = b.abs().max().item()
        bound = self.atol + self.atol_scale * scale + self.rtol * b.abs()
        abs_err = d.max().item()
        rel = torch.where(d > 0, d / b.abs().clamp_min(1e-300), torch.zeros_like(d))
        rel_err = rel.max().item()
        w = self.worst.setdefault(name, {"max_abs": 0.0, "max_rel": 0.0, "count": 0})
        w["max_abs"] = max(w["max_abs"], abs_err)
        w["max_rel"] = max(w["max_rel"], rel_err)
        w["count"] += 1
        if not bool((d <= bound).all()):
            self.failures.append({"quantity": name, "where": where, "max_abs": abs_err, "max_rel": rel_err})

    @property
    def passed(self):
        return not self.failures


def snapshot(model, opt):
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())


def restore(model, opt, state):
    model.load_state_dict(state[0])
    opt.load_state_dict(state[1])


def run_update(train_apuf, model, opt, cache, batch, targs, device, batched):
    targs.batch_frames = batched
    trace = {}
    out = train_apuf.optimizer_update(model, opt, cache, list(batch), targs, device, trace=trace)
    params = [p.detach().clone() for p in model.parameters()]
    moments = []
    for p in model.parameters():
        st = opt.state.get(p, {})
        moments.append((st.get("exp_avg"), st.get("exp_avg_sq")))
    moments = [(None if m is None else m.detach().clone(), None if v is None else v.detach().clone())
               for m, v in moments]
    return out, trace, params, moments


def compare_update(cmp, ref, alt, where):
    out_r, tr_r, par_r, mom_r = ref
    out_a, tr_a, par_a, mom_a = alt
    if not tr_a.get("batched") or tr_r.get("batched"):
        cmp.failures.append({"where": where, "reason": "path selection: batched path not taken or loop not looped"})
    if len(tr_r["frames"]) != len(tr_a["frames"]):
        cmp.failures.append({"where": where, "reason": "frame count"})
        return
    for k, (fr, fa) in enumerate(zip(tr_r["frames"], tr_a["frames"])):
        for key in ("energy", "force", "stress", "loss", "le", "lf", "ls"):
            cmp(f"frame_{key}", fa[key], fr[key], f"{where} frame {k}")
    for key in ("loss", "energy", "force", "grad_norm"):
        cmp(f"batch_{key}", out_a[key], out_r[key], where)
    if out_a["stress_samples"] != out_r["stress_samples"] or out_a["frames"] != out_r["frames"]:
        cmp.failures.append({"where": where, "reason": "stress_samples/frames differ"})
    if len(out_a["stress_values"]) != len(out_r["stress_values"]):
        cmp.failures.append({"where": where, "reason": "stress value count"})
    else:
        for x, y in zip(out_a["stress_values"], out_r["stress_values"]):
            cmp("batch_stress_values", x, y, where)
    for i, (ga, gr) in enumerate(zip(tr_a["grad_pre_clip"], tr_r["grad_pre_clip"])):
        cmp("grad_pre_clip", ga, gr, f"{where} param {i}")
    for i, (pa, pr) in enumerate(zip(par_a, par_r)):
        cmp("param_after_step", pa, pr, f"{where} param {i}")
    for i, ((ma, va), (mr, vr)) in enumerate(zip(mom_a, mom_r)):
        cmp("adam_exp_avg", ma, mr, f"{where} param {i}")
        cmp("adam_exp_avg_sq", va, vr, f"{where} param {i}")


def flag_param_steps(torch, ref, alt, lr):
    """float32 report: parameter elements whose post-step values differ by > 1 % of lr."""
    flagged = []
    grads = ref[1]["grad_pre_clip"]
    gmax = max((g.abs().max().item() for g in grads if g is not None), default=0.0)
    for i, (pa, pr, g) in enumerate(zip(alt[2], ref[2], grads)):
        d = (pa - pr).abs()
        idx = (d > PARAM_FLAG_FRACTION_OF_LR * lr).nonzero()
        for row in idx[:20].tolist():
            gi = g[tuple(row)].item() if g is not None else 0.0
            ga = alt[1]["grad_pre_clip"][i][tuple(row)].item() if g is not None else 0.0
            flagged.append({"param": i, "index": row, "delta_over_lr": d[tuple(row)].item() / lr,
                            "grad_over_max_grad": abs(gi) / gmax if gmax else None,
                            "grad_sign_differs": (gi > 0) != (ga > 0)})
    return flagged


# ------------------------------------------------------------------ driver

def build(args, dtype_name, torch, train_apuf):
    from src.apuf_invariant import APUFInvariant
    device = torch.device(args.device)
    dtype = {"float64": torch.float64, "float32": torch.float32}[dtype_name]
    structures = fixture_structures(args.xyz)
    names = sorted(structures)
    cache = train_apuf.make_cache([structures[n] for n in names], torch.device("cpu"), args.cutoff,
                                  neighbor_skin=train_apuf.TRAINING_NEIGHBOR_SKIN)
    cache = [train_apuf._transfer_item(item, device) for item in cache_as(cache, dtype)]
    position = {n: k for k, n in enumerate(names)}
    defaults = train_apuf.build_arg_parser().parse_args([])
    targs = argparse.Namespace(**vars(defaults))
    targs.volume_guard = args.volume_guard
    torch.manual_seed(args.seed)
    model = APUFInvariant(max_z=118, hidden=targs.hidden, rank=targs.rank, radial_channels=targs.radial_channels,
                          cutoff=args.cutoff, decay=targs.envelope_decay, radial_scalars=targs.radial_scalars,
                          radial_species=targs.radial_species, angular_quadrupole=targs.angular_quadrupole,
                          angular_species_rank=targs.angular_species_rank)
    model = model.to(device=device, dtype=torch.float32)
    train_apuf.fit_elemental_reference(model, [structures[n] for n in names], device)
    model = model.to(dtype=dtype)
    model.train()
    return device, cache, position, targs, model


def batches(args, position, train_apuf, n):
    """[(label, batch indices, stress_per_batch, grad_clip)] in replay order."""
    plan = []
    for clip_name, clip in (("default_clip", None), ("tight_clip", TIGHT_CLIP)):
        for name, frames, spb in SCENARIOS:
            plan.append((f"{name}/{clip_name}", [position[f] for f in frames], spb, clip))
    sampler = train_apuf.CoverageShuffle(n, args.seed)
    steps = n - 1                      # < train size: main() takes sampler.take(steps)
    for epoch in range(1, args.sampler_epochs + 1):
        indices = sampler.take(steps)
        for start in range(0, len(indices), args.batch_size):
            plan.append((f"sampler/epoch{epoch}/update{start // args.batch_size}",
                         indices[start:start + args.batch_size], None, None))
    return plan


def replay(args, dtype_name, max_updates=None):
    import torch
    import train_apuf
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device, cache, position, targs, model = build(args, dtype_name, torch, train_apuf)
    opt = torch.optim.AdamW(model.parameters(), lr=targs.lr)
    if dtype_name == "float64":
        cmp = Comparator(torch, FLOAT64_RTOL, FLOAT64_ATOL)
        floor = None
    else:
        cmp = Comparator(torch, FLOAT32_RTOL, 0.0, FLOAT32_ATOL_SCALE)
        floor = Comparator(torch, FLOAT32_RTOL, 0.0, FLOAT32_ATOL_SCALE)
    default_clip, default_spb = targs.grad_clip, targs.stress_per_batch
    plan = batches(args, position, train_apuf, len(cache))
    if max_updates is not None:
        plan = plan[:max_updates]
    flagged, clip_engaged = [], 0
    for label, batch, spb, clip in plan:
        targs.stress_per_batch = default_spb if spb is None else spb
        targs.grad_clip = default_clip if clip is None else clip
        state = snapshot(model, opt)
        alt = run_update(train_apuf, model, opt, cache, batch, targs, device, batched=True)
        if floor is not None:
            restore(model, opt, state)
            again = run_update(train_apuf, model, opt, cache, batch, targs, device, batched=False)
        restore(model, opt, state)
        ref = run_update(train_apuf, model, opt, cache, batch, targs, device, batched=False)
        compare_update(cmp, ref, alt, label)
        if floor is not None:
            compare_update_loop_floor(floor, ref, again, label)
            flagged.extend({"update": label, **f} for f in flag_param_steps(torch, ref, alt, targs.lr))
        clip_engaged += int(targs.grad_clip > 0 and ref[0]["grad_norm"].item() > targs.grad_clip)
    report = {"dtype": dtype_name, "device": str(device), "updates": len(plan),
              "updates_with_clip_engaged": clip_engaged,
              "tolerance": ({"rtol": FLOAT64_RTOL, "atol": FLOAT64_ATOL} if floor is None else
                            {"rtol": FLOAT32_RTOL, "atol": f"{FLOAT32_ATOL_SCALE} x max|reference| per tensor"}),
              "batched_vs_loop": cmp.worst, "failures": cmp.failures[:50], "failure_count": len(cmp.failures),
              "passed": cmp.passed}
    if floor is not None:
        report["loop_vs_loop_floor"] = floor.worst
        report["param_elements_moved_over_1pct_lr"] = flagged[:200]
        report["param_elements_flagged"] = len(flagged)
        report["gated"] = False
    else:
        report["gated"] = True
    return report


def compare_update_loop_floor(floor, ref, again, label):
    """Loop vs loop from the same state: the nondeterminism floor of the reference itself."""
    saved = again[1].get("batched")
    again[1]["batched"] = True             # satisfy the path-selection check in compare_update
    compare_update(floor, ref, again, label)
    again[1]["batched"] = saved


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xyz", default=str(ROOT / "examples" / "Li.xyz"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sampler-epochs", type=int, default=3)
    ap.add_argument("--volume-guard", default="hostside", choices=["sync", "hostside", "off"])
    ap.add_argument("--float32-updates", type=int, default=20, help="length of the short float32 replay")
    ap.add_argument("--json-out", type=Path, default=None)
    return ap


def main(argv=None):
    from tools.provenance import run_provenance
    args = build_parser().parse_args(argv)
    report = {"float64": replay(args, "float64"),
              "float32": replay(args, "float32", max_updates=args.float32_updates),
              "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "provenance": run_provenance(device=args.device, argv=argv)}
    report["gate"] = "PASS" if report["float64"]["passed"] else "FAIL"
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    summary = {k: {"passed": report[k]["passed"], "failure_count": report[k]["failure_count"],
                   "worst": report[k]["batched_vs_loop"]} for k in ("float64", "float32")}
    print(json.dumps({"gate": report["gate"], **summary}, indent=1))
    return 0 if report["float64"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
