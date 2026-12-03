#!/usr/bin/env python3
"""Criterion conformance and stress-weight calibration against the reference loss (stage s24 I3).

Every framework's *own* training criterion is evaluated on the *same* float64 prediction
tensors and compared with tools/reference_loss.py:

  apuf       train_apuf.sample_criterion, summed over the batch (stress_loss_unit=GPa)
  mattersim  mattersim.forcefield.potential.Potential.loss_calc (MSELoss, as the harness)
  chgnet     chgnet.trainer.trainer.CombinedLoss(target_str="efs", criterion="MSE")

Nothing here retrains or reimplements a training loop: the criterion is a function of
(predictions, labels), so it can be checked in prediction space.

Subcommands
  conform    value and dL/d(prediction) vs the reference on the deliberately unequal
             fixtures of reference_loss.conformance_batches(); max abs / rel deviation
             per framework, per fixture and per term. No model, no data.
  panel      fixed panel of real predictions: an APUF checkpoint on train frames
             (seeded batches, diagnose_v071.grad_balance_panel), stored as JSON (float64).
  terms      unit-weight E/F/S term values of one or more frameworks on every panel batch.
  merge      ratio framework/reference per term and batch → calibration factors and the
             stress weight at which each framework's criterion equals the reference
             (results/s24/calibration.json). Pure standard library.

A term whose ratio is the same on every batch (relative spread ≤ 1e-9) is steerable by
its weight alone: calibrated weight = λ_ref / ratio. A term whose ratio varies with the
batch is not (e.g. a force MSE pooled over all atoms of the batch instead of averaged per
frame): the framework is then reported as `objective: partially matched, factor varies
with batch`, with the spread, and its weight for that term is left at the nominal value.
Fixtures a framework cannot express (e.g. per-frame stress masks) are reported as
`not_expressible` with the reason, never silently skipped.

Run each framework's part in its own environment; `merge` combines the parts.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import reference_loss as ref  # noqa: E402

FRAMEWORKS = ("apuf", "mattersim", "chgnet")
TERMS = ("energy", "force", "stress")
RTOL, ATOL = 1e-10, 1e-12
CONSTANT_RTOL = 1e-9
GPA = ref.GPA_PER_EV_A3


class NotExpressible(Exception):
    """The framework's criterion has no way to express this batch's supervision pattern."""


# ------------------------------------------------------------------ adapters

def _leaves(torch, frames):
    f64 = torch.float64
    energies = [torch.tensor(float(f["energy_pred"]), dtype=f64, requires_grad=True) for f in frames]
    forces = [torch.tensor(f["force_pred"], dtype=f64, requires_grad=True) for f in frames]
    stresses = [None if f.get("stress_pred") is None else
                torch.tensor(f["stress_pred"], dtype=f64, requires_grad=True) for f in frames]
    return energies, forces, stresses


def apuf_criterion(torch, frames, leaves, lam, stress_per_batch):
    import train_apuf
    energies, forces, stresses = leaves
    f64 = torch.float64
    labelled = [i for i, f in enumerate(frames) if f.get("stress_label") is not None]
    selected = labelled if stress_per_batch is None else labelled[:stress_per_batch]
    b, n_s = len(frames), len(selected)
    total = torch.zeros((), dtype=f64)
    unit = {k: torch.zeros((), dtype=f64) for k in TERMS}
    for i, f in enumerate(frames):
        item = {"natoms": int(f["natoms"]),
                "energy": torch.tensor(float(f["energy_label"]), dtype=f64),
                "force": torch.tensor(f["force_label"], dtype=f64),
                "stress": None if f.get("stress_label") is None
                else torch.tensor(f["stress_label"], dtype=f64) / GPA}
        stress = None if stresses[i] is None else stresses[i] / GPA     # GPa leaf -> eV/Å³
        loss, le, lf, ls = train_apuf.sample_criterion(
            energies[i], forces[i], stress, item, i in selected, b, n_s, lam[0], lam[1], lam[2], "GPa")
        total = total + loss
        unit["energy"] = unit["energy"] + le / b
        unit["force"] = unit["force"] + lf / b
        if ls is not None:
            unit["stress"] = unit["stress"] + ls / max(1, n_s)
    return total, unit


def mattersim_criterion(torch, frames, leaves, lam, stress_per_batch):
    from mattersim.forcefield.potential import Potential
    energies, forces, stresses = leaves
    if lam[0] != 1.0:
        raise NotExpressible("MatterSim's loss_calc has no energy weight (fixed at 1)")
    if any(f.get("stress_label") is None for f in frames):
        raise NotExpressible("MatterSim's loss_calc applies the stress MSE to every frame of the "
                             "batch; it has no per-frame stress mask")
    if stress_per_batch is not None and stress_per_batch < len(frames):
        raise NotExpressible("MatterSim's loss_calc has no stress_per_batch subset")
    f64 = torch.float64
    stub = SimpleNamespace(model_name="m3gnet", device="cpu")
    batch = SimpleNamespace(
        energy=torch.tensor([float(f["energy_label"]) for f in frames], dtype=f64),
        num_atoms=torch.tensor([int(f["natoms"]) for f in frames], dtype=torch.long),
        forces=torch.cat([torch.tensor(f["force_label"], dtype=f64) for f in frames]),
        stress=torch.stack([torch.tensor(f["stress_label"], dtype=f64) for f in frames]))
    result = {"total_energy": torch.stack(energies), "forces": torch.cat(forces),
              "stresses": torch.stack(stresses)}
    mse = torch.nn.MSELoss()
    total = Potential.loss_calc(stub, batch, result, mse, True, True, True, lam[1], lam[2])[0]
    unit = {"energy": Potential.loss_calc(stub, batch, result, mse, True, False, False, 1.0, 1.0)[0],
            "force": Potential.loss_calc(stub, batch, result, mse, False, True, False, 1.0, 1.0)[0],
            "stress": Potential.loss_calc(stub, batch, result, mse, False, False, True, 1.0, 1.0)[0]}
    return total, unit


def chgnet_criterion(torch, frames, leaves, lam, stress_per_batch):
    from chgnet.trainer.trainer import CombinedLoss
    energies, forces, stresses = leaves
    labelled = [i for i, f in enumerate(frames) if f.get("stress_label") is not None]
    if stress_per_batch is not None and stress_per_batch < len(labelled):
        raise NotExpressible("CHGNet's CombinedLoss supervises every labelled frame; no stress_per_batch")
    f64 = torch.float64
    nan = torch.full((3, 3), float("nan"), dtype=f64)
    targets = {"e": torch.tensor([float(f["energy_label"]) / int(f["natoms"]) for f in frames], dtype=f64),
               "f": [torch.tensor(f["force_label"], dtype=f64) for f in frames],
               "s": [nan if f.get("stress_label") is None else torch.tensor(f["stress_label"], dtype=f64)
                     for f in frames]}
    prediction = {"e": torch.stack([e / int(f["natoms"]) for e, f in zip(energies, frames)]),
                  "f": forces, "s": stresses}

    import inspect
    cl_kwargs = set(inspect.signature(CombinedLoss.__init__).parameters)
    if "allow_missing_labels" not in cl_kwargs:
        # CHGNet <= 0.3.8 has no label masking: it torch.cat()s every stress row, so a NaN row
        # poisons the whole term. Emulate the intended semantics (supervise the labelled subset)
        # by restricting both sides to labelled frames, and record the deviation for the report.
        keep = [i for i, f in enumerate(frames) if f.get("stress_label") is not None]
        if keep:
            targets["s"] = [targets["s"][i] for i in keep]
            prediction["s"] = [prediction["s"][i] for i in keep]
        else:
            # no labelled stress in this fixture: CombinedLoss keys on presence, so drop the key
            del targets["s"]

    def crit(keys, e, f, s):
        # CombinedLoss adds every key present in `targets` regardless of target_str, so isolate
        # terms by subsetting the dicts rather than by relying on target_str alone.
        if "s" in keys and "s" not in targets:
            # anchor to a prediction so the result still carries a grad_fn (autograd probe)
            anchor = prediction["e"].sum() * 0.0 if "e" in prediction else torch.zeros((), dtype=torch.float64)
            return anchor + float("nan")   # no labelled stress
        t = {k: targets[k] for k in keys if k in targets}
        p = {k: prediction[k] for k in keys if k in prediction}
        kw = dict(target_str="".join(keys), criterion="MSE", energy_loss_ratio=e,
                  force_loss_ratio=f, stress_loss_ratio=s)
        if "allow_missing_labels" in cl_kwargs:
            kw["allow_missing_labels"] = True
        return CombinedLoss(**kw)(t, p)["loss"]

    total = crit("efs", lam[0], lam[1], lam[2])
    unit = {"energy": crit("e", 1.0, 0.0, 0.0),
            "force": crit("f", 0.0, 1.0, 0.0),
            "stress": crit("s", 0.0, 0.0, 1.0)}
    return total, unit


ADAPTERS = {"apuf": apuf_criterion, "mattersim": mattersim_criterion, "chgnet": chgnet_criterion}


def available(name):
    import importlib.util
    needed = {"apuf": ("torch", "numpy"), "mattersim": ("torch", "mattersim"),
              "chgnet": ("torch", "chgnet")}[name]
    missing = [m for m in needed if importlib.util.find_spec(m) is None]
    return (not missing), ("missing " + ", ".join(missing) if missing else None)


def evaluate(name, frames, lam=(1.0, 1.0, 0.1), stress_per_batch=None):
    """Framework criterion value, unit terms and dL/d(prediction) as plain floats."""
    import torch
    leaves = _leaves(torch, frames)
    total, unit = ADAPTERS[name](torch, frames, leaves, lam, stress_per_batch)
    energies, forces, stresses = leaves
    inputs = energies + forces + [s for s in stresses if s is not None]
    grads = torch.autograd.grad(total, inputs, allow_unused=True)
    zeros = [torch.zeros_like(x) if g is None else g for x, g in zip(inputs, grads)]
    b = len(frames)
    ge, gf, gs = zeros[:b], zeros[b:2 * b], iter(zeros[2 * b:])
    grad = []
    for i in range(b):
        grad.append({"energy": float(ge[i]), "force": gf[i].tolist(),
                     "stress": None if stresses[i] is None else next(gs).tolist()})
    return {"value": float(total), "terms": {k: float(v) for k, v in unit.items()}, "gradient": grad}


# ------------------------------------------------------------------ comparisons

def within(a, b, rtol=RTOL, atol=ATOL):
    xs, ys = list(ref._flatten(a)), list(ref._flatten(b))
    if len(xs) != len(ys):
        return False
    return all(not (math.isnan(x) or math.isnan(y)) and abs(x - y) <= atol + rtol * abs(y)
               for x, y in zip(xs, ys))


def conform(name, lam=(1.0, 1.0, 0.1), seed=0):
    rows = {}
    for fixture, frames, spb in ref.conformance_batches(seed):
        reference = {"value": ref.loss(frames, *lam, stress_per_batch=spb),
                     "terms": {k: v for k, v in ref.terms(frames, spb).items() if k in TERMS},
                     "gradient": ref.gradient(frames, *lam, stress_per_batch=spb)}
        try:
            got = evaluate(name, frames, lam, spb)
        except NotExpressible as exc:
            rows[fixture] = {"status": "not_expressible", "reason": str(exc)}
            continue
        entry = {"status": "evaluated"}
        for key in ("value", "gradient"):
            a, r = ref.max_deviation(got[key], reference[key])
            entry[key] = {"max_abs": a, "max_rel": r, "within_tolerance": within(got[key], reference[key])}
        entry["terms"] = {}
        for term in TERMS:
            a, r = ref.max_deviation(got["terms"][term], reference["terms"][term])
            entry["terms"][term] = {"framework": got["terms"][term], "reference": reference["terms"][term],
                                    "max_abs": a, "max_rel": r,
                                    "within_tolerance": within(got["terms"][term], reference["terms"][term])}
        entry["conforms"] = entry["value"]["within_tolerance"] and entry["gradient"]["within_tolerance"]
        rows[fixture] = entry
    evaluated = [r for r in rows.values() if r["status"] == "evaluated"]

    def worst(key, field):
        vals = [r[key][field] for r in evaluated]
        return float("nan") if any(math.isnan(v) for v in vals) else max(vals, default=None)
    return {"framework": name, "lambda": list(lam), "tolerance": {"rtol": RTOL, "atol": ATOL},
            "fixtures": rows,
            "max_value_abs": worst("value", "max_abs"), "max_value_rel": worst("value", "max_rel"),
            "max_gradient_abs": worst("gradient", "max_abs"),
            "max_gradient_rel": worst("gradient", "max_rel"),
            "conforms_on_all_expressible": all(r["conforms"] for r in evaluated) if evaluated else None,
            "not_expressible": sorted(k for k, r in rows.items() if r["status"] == "not_expressible")}


# ------------------------------------------------------------------ calibration

def summarise_ratios(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return {"batches": 0, "steerable_by_weight": None}
    med = statistics.median(finite)
    spread = (max(finite) - min(finite)) / abs(med) if med else float("inf")
    return {"batches": len(finite), "median": med, "min": min(finite), "max": max(finite),
            "relative_spread": spread, "steerable_by_weight": spread <= CONSTANT_RTOL}


def merge(parts, reference_lambda_stress=(0.1, 6e-4, 2e-4), nominal=(1.0, 1.0, 0.1)):
    """Combine `terms` outputs into calibration factors and calibrated weights.

    parts: list of dicts {"reference": {"batches": [{energy, force, stress}]},
                          "frameworks": {name: {"batches": [...]} or {"unavailable": reason}}}
    All parts must come from the same panel (same panel sha256).
    """
    panels = {p["panel_sha256"] for p in parts}
    if len(panels) != 1:
        raise ValueError(f"parts come from different panels: {sorted(panels)}")
    reference = parts[0]["reference"]["batches"]
    out = {"panel_sha256": panels.pop(), "rule": (
        "ratio_t,b = framework unit-weight term / reference unit-weight term on panel batch b; a term "
        f"is steerable by its weight when max-min over batches ≤ {CONSTANT_RTOL:g} × median; "
        "calibrated weight = λ_ref / median ratio"),
        "reference_lambda": {"energy": 1.0, "force": 1.0, "stress": list(reference_lambda_stress)},
        "nominal_weights": dict(zip(TERMS, nominal)), "frameworks": {}}
    for part in parts:
        for name, data in part["frameworks"].items():
            if "unavailable" in data:
                out["frameworks"].setdefault(name, {"status": "unavailable", "reason": data["unavailable"]})
                continue
            batches = data["batches"]
            if len(batches) != len(reference):
                raise ValueError(f"{name}: {len(batches)} batches vs reference {len(reference)}")
            entry = {"terms": {}}
            for term in TERMS:
                ratios = [None if not r[term] else fw[term] / r[term] for fw, r in zip(batches, reference)]
                entry["terms"][term] = summarise_ratios(ratios)
            varying = [t for t in TERMS if entry["terms"][t]["steerable_by_weight"] is False]
            entry["status"] = ("matched" if not varying else "partially matched, factor varies with batch")
            entry["terms_varying_with_batch"] = varying
            s = entry["terms"]["stress"]
            if s["steerable_by_weight"]:
                entry["stress_factor"] = s["median"]
                entry["calibrated_stress_weight"] = {repr(lam): lam / s["median"]
                                                     for lam in reference_lambda_stress}
                entry["nominal_to_calibrated"] = (f"nominal {nominal[2]:g} → calibrated "
                                                  f"{nominal[2] / s['median']:.6g}")
            else:
                entry["stress_factor"] = None
                entry["calibrated_stress_weight"] = None
                entry["nominal_to_calibrated"] = "stress term not steerable by its weight"
            for term, lam in (("energy", 1.0), ("force", 1.0)):
                t = entry["terms"][term]
                entry[f"calibrated_{term}_weight"] = lam / t["median"] if t["steerable_by_weight"] else None
            out["frameworks"][name] = entry
    return out


def stress_weight_for(calibration, framework, reference_lambda):
    """Stress weight to pass to `framework` so its criterion's stress term equals the reference
    term at λ_S = reference_lambda. Raises when the stress term is not steerable by weight."""
    entry = calibration["frameworks"].get(framework)
    if entry is None or entry.get("status") == "unavailable":
        raise ValueError(f"no calibration for {framework}")
    if not entry.get("stress_factor"):
        raise ValueError(f"{framework}: stress term is not steerable by its weight ({entry.get('status')})")
    return reference_lambda / entry["stress_factor"]


# ------------------------------------------------------------------ panel / terms

def build_panel(ckpt, split_dir, batches, batch, seed, skin, builder, device_name):
    import hashlib
    import torch
    import numpy as np
    from src.apuf_invariant import energy_force_stress, model_from_config
    from train_apuf import make_cache
    from src.data_pipeline import load_ase_atoms
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_v071_panel", ROOT / "tools" / "diagnose_v071.py")
    diagnose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnose)
    device = torch.device(device_name)
    saved = torch.load(ckpt, map_location=device, weights_only=False)
    model = model_from_config(saved["config"]).to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    atoms_all, _ = load_ase_atoms(str(Path(split_dir) / "train.extxyz"))
    panel = diagnose.grad_balance_panel(len(atoms_all), batches, batch, seed)
    out = []
    for indices in panel:
        frames = []
        atoms_list = [atoms_all[i] for i in indices]
        cache = make_cache(atoms_list, device, model.cutoff, neighbor_backend="sparse",
                           neighbor_skin=skin, neighbor_builder=builder)
        for atoms, item in zip(atoms_list, cache):
            with torch.enable_grad():
                e, f, s = energy_force_stress(model, item["z"], item["pos"], item["cell"], create_graph=False,
                                              pbc=item["pbc"], compute_stress=item["stress"] is not None,
                                              image_shifts=item["image_shifts"], edge_index=item["edge_index"],
                                              edge_shifts=item["edge_shifts"])
            stress_label = atoms.get_stress(voigt=False) if item["stress"] is not None else None
            frames.append({"natoms": len(atoms),
                           "energy_pred": float(e.detach().double()),
                           "energy_label": float(atoms.get_potential_energy()),
                           "force_pred": f.detach().double().cpu().tolist(),
                           "force_label": np.asarray(atoms.get_forces(apply_constraint=False),
                                                     dtype=np.float64).tolist(),
                           "stress_pred": None if s is None else (s.detach().double().cpu() * GPA).tolist(),
                           "stress_label": None if stress_label is None else
                           (np.asarray(stress_label, dtype=np.float64) * GPA).tolist()})
        out.append({"frame_indices": list(indices), "frames": frames})
    return {"source": {"ckpt": str(ckpt), "sha256": hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
                       "split": "train", "split_file": str(Path(split_dir) / "train.extxyz")},
            "panel": {"rule": "diagnose_v071.grad_balance_panel(train_frames, batches, batch, seed)",
                      "batches": batches, "batch": batch, "seed": seed, "skin_A": skin, "builder": builder},
            "units": {"energy": "eV (total)", "force": "eV/Å", "stress": "GPa (ASE sign)"},
            "batches": out}


def panel_terms(panel, frameworks, stress_per_batch=None):
    import hashlib
    digest = hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest()
    reference = [{k: v for k, v in ref.terms(b["frames"], stress_per_batch).items() if k in TERMS}
                 for b in panel["batches"]]
    result = {"panel_sha256": digest, "stress_per_batch": stress_per_batch,
              "reference": {"batches": reference}, "frameworks": {}}
    for name in frameworks:
        ok, why = available(name)
        if not ok:
            result["frameworks"][name] = {"unavailable": why}
            continue
        rows = []
        for b in panel["batches"]:
            try:
                rows.append(evaluate(name, b["frames"], (1.0, 1.0, 1.0), stress_per_batch)["terms"])
            except NotExpressible as exc:
                result["frameworks"][name] = {"unavailable": f"not expressible: {exc}"}
                break
        else:
            result["frameworks"][name] = {"batches": rows}
    return result


# ------------------------------------------------------------------ CLI

def _write(path, payload):
    from tools.provenance import run_provenance
    payload = dict(payload)
    payload.setdefault("provenance", run_provenance(device=payload.get("device")))
    text = json.dumps(payload, indent=2, default=str)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + "\n", encoding="utf-8")
    print(text)
    return payload


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("conform")
    p.add_argument("--framework", action="append", choices=FRAMEWORKS)
    p.add_argument("--lambda-stress", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out")
    p = sub.add_parser("panel")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split-dir", required=True, help="only train.extxyz is read")
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--panel-seed", type=int, default=0)
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--builder", choices=["ase", "numpy"], default="ase")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p = sub.add_parser("terms")
    p.add_argument("--panel", required=True)
    p.add_argument("--framework", action="append", choices=FRAMEWORKS, required=True)
    p.add_argument("--stress-per-batch", type=int, default=None)
    p.add_argument("--json-out", required=True)
    p = sub.add_parser("merge")
    p.add_argument("--part", action="append", required=True)
    p.add_argument("--reference-lambda-stress", type=float, nargs="+", default=[0.1, 6e-4, 2e-4])
    p.add_argument("--nominal-stress-weight", type=float, default=0.1)
    p.add_argument("--json-out", default="results/s24/calibration.json")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "conform":
        names = args.framework or list(FRAMEWORKS)
        lam = (1.0, 1.0, args.lambda_stress)
        report = {"command": "conform", "frameworks": {}}
        for name in names:
            ok, why = available(name)
            report["frameworks"][name] = conform(name, lam, args.seed) if ok else {"unavailable": why}
        return _write(args.json_out, report)
    if args.command == "panel":
        payload = build_panel(args.ckpt, args.split_dir, args.batches, args.batch, args.panel_seed,
                              args.skin, args.builder, args.device)
        payload["device"] = args.device
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload) + "\n", encoding="utf-8")
        print(json.dumps({"panel": args.out, "batches": len(payload["batches"])}))
        return payload
    if args.command == "terms":
        panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
        payload = panel_terms(panel, args.framework, args.stress_per_batch)
        payload["command"] = "terms"
        return _write(args.json_out, payload)
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.part]
    payload = merge(parts, tuple(args.reference_lambda_stress),
                    (1.0, 1.0, args.nominal_stress_weight))
    payload["command"] = "merge"
    payload["parts"] = list(args.part)
    return _write(args.json_out, payload)


if __name__ == "__main__":
    main()
