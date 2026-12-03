#!/usr/bin/env python3
"""Host↔device synchronisation census of the APUF optimizer update (stage s24 I2).

Two complementary views; no fixes are made here.

static   AST scan of the functions on the training path for every construct that *can*
         force a device read when its operand is a CUDA tensor: .item(), .cpu(), .tolist(),
         .numpy(), .nonzero(), torch.nonzero, bool(), float(), int(), and `if`/`while`
         tests that call a tensor reduction (.any()/.all()). Reports file:line, the
         enclosing function and the source line. Static analysis cannot know operand
         types, so these are *candidates*; pure standard library.
dynamic  runs real optimizer updates (train_apuf.optimizer_update on real train frames)
         under torch.cuda.set_sync_debug_mode("warn") and records every synchronising
         operation with the Python file:line that triggered it. Reports syncs per update
         per site. CUDA only (the debug mode is a no-op on CPU).

  python tools/sync_census.py static --json-out results/s24/sync_static.json
  python tools/sync_census.py dynamic --split-dir S --updates 20 --warmup 3 \
      --volume-guard sync --json-out results/s24/sync_dynamic_sync.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Functions executed by one optimizer update (train_apuf.optimizer_update and everything
# it calls in this repository on the sparse training path).
TRAINING_PATH = {
    "train_apuf.py": ("optimizer_update", "training_sample_loss", "sample_criterion",
                      "stress_residual_for_loss"),
    "src/apuf_invariant.py": ("energy_force_stress", "forward", "_forward_sparse", "_gaussian_basis",
                              "_gram", "_quadrupole_gram"),
}
METHOD_SITES = {"item", "cpu", "tolist", "numpy", "nonzero"}
BUILTIN_SITES = {"bool", "float", "int"}
REDUCTIONS = {"any", "all"}


def _category(node):
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in METHOD_SITES:
            if func.attr == "nonzero" and isinstance(func.value, ast.Name) and func.value.id == "torch":
                return "torch.nonzero"
            return "." + func.attr + "()"
        if isinstance(func, ast.Name) and func.id in BUILTIN_SITES and node.args:
            return func.id + "()"
    return None


def _tests_reduction(test):
    for sub in ast.walk(test):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in REDUCTIONS:
            return True
    return False


def scan_source(source, filename, functions=None):
    """Candidate sync sites in `source`, limited to `functions` (names) when given."""
    tree = ast.parse(source, filename)
    lines = source.splitlines()
    sites = []

    def visit(node, owner):
        for child in ast.iter_child_nodes(node):
            name = owner
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = child.name
            if functions is None or name in functions:
                category = _category(child)
                if category:
                    sites.append({"file": filename, "line": child.lineno, "function": name,
                                  "category": category, "source": lines[child.lineno - 1].strip()})
                if isinstance(child, (ast.If, ast.While)) and _tests_reduction(child.test):
                    sites.append({"file": filename, "line": child.lineno, "function": name,
                                  "category": "if <tensor reduction>",
                                  "source": lines[child.lineno - 1].strip()})
            visit(child, name)

    visit(tree, None)
    unique = {(s["file"], s["line"], s["category"]): s for s in sites}
    return sorted(unique.values(), key=lambda s: (s["file"], s["line"], s["category"]))


def static_census(paths=None):
    paths = TRAINING_PATH if paths is None else paths
    sites = []
    for rel, functions in paths.items():
        source = (ROOT / rel).read_text(encoding="utf-8")
        sites.extend(scan_source(source, rel, set(functions)))
    by_function = {}
    for s in sites:
        key = f"{s['file']}::{s['function']}"
        by_function[key] = by_function.get(key, 0) + 1
    return {"command": "static", "scope": {k: list(v) for k, v in paths.items()},
            "rule": "candidate = construct that reads the device when its operand is a CUDA tensor; "
                    "operand types are not known statically",
            "candidates": len(sites), "by_function": by_function, "sites": sites}


def dynamic_census(split_dir, updates, warmup, batch, seed, volume_guard, device_name="cuda",
                   max_frames=None):
    import traceback
    import warnings
    import torch
    import train_apuf
    from src.apuf_invariant import APUFInvariant
    from src.data_pipeline import load_ase_atoms

    device = torch.device(device_name)
    if device.type != "cuda":
        raise SystemExit("dynamic census needs CUDA: set_sync_debug_mode only reports CUDA syncs")
    defaults = train_apuf.build_arg_parser().parse_args([])
    args = argparse.Namespace(**vars(defaults))
    args.batch_size = batch
    args.stress_per_batch = batch
    args.grad_clip = 1.0
    args.volume_guard = volume_guard
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, _ = load_ase_atoms(str(Path(split_dir) / "train.extxyz"))
    sampler = train_apuf.CoverageShuffle(len(train), seed)
    order = sampler.take((updates + warmup) * batch)
    used = sorted(set(order))
    position = {ix: k for k, ix in enumerate(used)}
    cache = train_apuf.make_cache([train[i] for i in used], device, defaults.cutoff,
                                  neighbor_skin=train_apuf.TRAINING_NEIGHBOR_SKIN)
    torch.manual_seed(seed)
    model = APUFInvariant(max_z=118).to(device=device, dtype=torch.float32)
    train_apuf.fit_elemental_reference(model, train, device)
    opt = torch.optim.AdamW(model.parameters(), lr=defaults.lr)
    batches = [[position[ix] for ix in order[k * batch:(k + 1) * batch]] for k in range(updates + warmup)]
    for b in batches[:warmup]:
        train_apuf.optimizer_update(model, opt, cache, b, args, device)
    torch.cuda.synchronize(device)

    records = []
    original = warnings.showwarning

    def rel(path):
        try:
            return str(Path(path).resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(path)

    def capture(message, category, filename, lineno, file=None, line=None):
        stack = [f for f in traceback.extract_stack()[:-1]
                 if rel(f.filename) != f.filename and "sync_census" not in f.filename]
        records.append({"message": str(message).splitlines()[0][:160], "file": rel(filename),
                        "line": lineno, "repo_stack": [f"{rel(f.filename)}:{f.lineno}" for f in stack][-4:]})

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = capture
        torch.cuda.set_sync_debug_mode("warn")
        try:
            for b in batches[warmup:]:
                train_apuf.optimizer_update(model, opt, cache, b, args, device)
        finally:
            torch.cuda.set_sync_debug_mode("default")
            warnings.showwarning = original
    torch.cuda.synchronize(device)
    sites = {}
    for r in records:
        key = (r["file"], r["line"])
        entry = sites.setdefault(key, {"file": r["file"], "line": r["line"], "count": 0,
                                       "message": r["message"], "repo_stack": r["repo_stack"]})
        entry["count"] += 1
    rows = sorted(sites.values(), key=lambda s: -s["count"])
    for row in rows:
        row["per_update"] = row["count"] / updates
    stressed = sum(1 for b in batches[warmup:] for k in b if cache[k]["stress"] is not None)
    return {"command": "dynamic", "device": str(device), "volume_guard": volume_guard,
            "updates": updates, "warmup": warmup, "batch": batch, "seed": seed,
            "stressed_frames_per_update": stressed / updates,
            "syncs_total": len(records), "syncs_per_update": len(records) / updates,
            "sites": rows,
            "rule": "torch.cuda.set_sync_debug_mode('warn') during timed updates only; one record per "
                    "synchronising CUDA call, attributed to the Python line that issued it"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("static")
    p.add_argument("--json-out")
    p = sub.add_parser("dynamic")
    p.add_argument("--split-dir", required=True, help="only train.extxyz is read")
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--volume-guard", choices=["sync", "hostside", "off"], default="sync")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json-out")
    return ap


def main(argv=None):
    from tools.provenance import run_provenance
    args = build_parser().parse_args(argv)
    if args.command == "static":
        report = static_census()
    else:
        report = dynamic_census(args.split_dir, args.updates, args.warmup, args.batch, args.seed,
                                args.volume_guard, args.device)
    report["provenance"] = run_provenance(device=report.get("device"), argv=argv)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
