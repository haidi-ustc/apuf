"""Validation-split seed standard deviation and kill margin (stage s24 I1, plan v2 §3).

Input: one `tools/diagnose_v071.py eval-ckpt --json-out` report per seed run of the
same configuration, each evaluated on the same split. Output: per metric the values,
mean, sample standard deviation (n − 1) and the margin M = 2 × sd used by the W2 arms
and the "efficiency fixed" accuracy check. With --denominators (a
tools/constant_baseline.py JSON for the same split) the normalised errors
(100 × model / constant, the "%" figures of the comparison table) get their own sd and
margin in percentage points.

Margins come from validation, never from test: --split test is refused.
Also exposed as `tools/diagnose_v071.py seed-sd`. Pure standard library.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = {"energy": "energy_mae_eV_atom", "force": "force_mae_eV_A", "stress": "stress_mae_eV_A3"}
UNITS = {"energy": "eV/atom", "force": "eV/Å", "stress": "eV/Å³ (nine entries)"}
ALLOWED_SPLITS = ("valid", "train")


def _metrics(report, split):
    if report.get("command") != "eval-ckpt":
        raise ValueError("expected an eval-ckpt report")
    group = report.get("groups", {}).get(split)
    if group is None:
        raise ValueError(f"report has no '{split}' group (evaluate with --split {split})")
    return group["metrics"][0]


def seed_sd(reports, split="valid", denominators=None, margin_factor=2.0):
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"seed sd is derived from {ALLOWED_SPLITS}, not {split!r}")
    if len(reports) < 2:
        raise ValueError("need at least two seed runs")
    digests = [r.get("model", {}).get("sha256") for r in reports]
    if None not in digests and len(set(digests)) != len(digests):
        raise ValueError("the same checkpoint appears twice; seeds must be distinct runs")
    denom = None
    if denominators is not None:
        denom = denominators["splits"][split]
    out = {"split": split, "runs": len(reports), "margin_rule": f"{margin_factor:g} × sample sd (n−1)",
           "checkpoints": [r.get("model", {}).get("ckpt") for r in reports], "metrics": {}}
    for short, key in METRICS.items():
        values = [_metrics(r, split)[key] for r in reports]
        if any(v is None for v in values):
            out["metrics"][short] = {"values": values, "note": "missing in at least one run"}
            continue
        entry = {"unit": UNITS[short], "values": values, "mean": statistics.mean(values),
                 "sd": statistics.stdev(values)}
        entry["margin"] = margin_factor * entry["sd"]
        if denom is not None:
            pct = [100.0 * v / denom[short] for v in values]
            entry["normalised_percent"] = {"denominator": denom[short], "values": pct,
                                           "mean": statistics.mean(pct), "sd_pp": statistics.stdev(pct),
                                           "margin_pp": margin_factor * statistics.stdev(pct)}
        out["metrics"][short] = entry
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="append", required=True, type=Path,
                    help="eval-ckpt JSON of one seed run (repeat per seed)")
    ap.add_argument("--split", default="valid", choices=ALLOWED_SPLITS)
    ap.add_argument("--denominators", type=Path, default=None, help="constant_baseline.py JSON")
    ap.add_argument("--margin-factor", type=float, default=2.0)
    ap.add_argument("--json-out", type=Path, default=None)
    return ap


def main(argv=None):
    from tools.provenance import run_provenance
    args = build_parser().parse_args(argv)
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.report]
    denom = json.loads(args.denominators.read_text(encoding="utf-8")) if args.denominators else None
    result = seed_sd(reports, args.split, denom, args.margin_factor)
    result["inputs"] = [str(p) for p in args.report]
    result["provenance"] = run_provenance(device=None, argv=argv)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
