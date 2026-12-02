from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import _sha256, prepare_dataset


def source_label_audit(path, source_digest):
    """Bind the conversion record to the source bytes, including unresolved items."""
    data = path.read_bytes()
    files = json.loads(data)["files"]
    if not isinstance(files, list) or not all(isinstance(item, dict) for item in files):
        raise ValueError(f"{path}: expected an array of per-file audit records")
    matches = [item for item in files if item.get("sha256") == source_digest]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one audit entry for source SHA-256 {source_digest}")
    item = matches[0]
    conversion = item.get("conversion")
    if (item.get("status") not in ("resolved", "declaration_only", "unresolved") or not isinstance(conversion, dict)
            or not all(isinstance(conversion.get(k), dict) for k in ("energy", "forces", "stress"))):
        raise ValueError(f"{path}: missing usable conversion record for this source")
    declaration = item.get("declaration") or {}
    verdicts = item.get("field_verdicts", {})
    if (not isinstance(declaration, dict) or not isinstance(verdicts, dict) or
            not all(isinstance(v, dict) for v in verdicts.values())):
        raise ValueError(f"{path}: invalid declaration metadata or field verdicts")
    fields = {k: v["declared"] for k, v in verdicts.items() if v.get("declared") is not None}
    fields.update(item.get("declared_fields", {}))
    if not declaration and fields:
        # Inline declarations are part of the digest-bound extxyz source.
        declaration = {"id": "extxyz-header", "sha256": source_digest}
    return {
        "audit_json": str(path.resolve()),
        "audit_sha256": hashlib.sha256(data).hexdigest(),
        "source_sha256": source_digest,
        "status": item["status"],
        "conversion": conversion,
        "declaration_id": declaration.get("id"),
        "declaration_sha256": declaration.get("sha256"),
        "declared_fields": fields,
        "field_verdicts": verdicts,
    }


def write_label_audit(report, out_dir, audit):
    if report["source_sha256"] != audit["source_sha256"]:
        raise ValueError("input changed between audit verification and split preparation")
    report["label_audit"] = audit
    if audit["field_verdicts"]:
        # The splitter copied the label bytes verbatim. Record their source
        # units, including any disputed claim alongside its measured verdict.
        fields = audit["declared_fields"]
        report["units"] = {"positions": fields.get("cell.unit", "Angstrom")}
        for key, field in (("energy", "energy.unit"), ("forces", "force.unit"), ("stress", "stress.unit")):
            if field in fields:
                report["units"][key] = fields[field]
    for name, split in report["splits"].items():
        split["sha256"] = _sha256(Path(out_dir) / f"{name}.extxyz")
    target = Path(out_dir) / "dataset_manifest.json"
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        tmp.chmod(target.stat().st_mode & 0o777)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description="Validate and automatically split an extxyz dataset.")
    p.add_argument("--input",required=True)
    p.add_argument("--out-dir",default="data/auto_split")
    p.add_argument("--train-ratio",type=float,default=0.8)
    p.add_argument("--valid-ratio",type=float,default=0.1)
    p.add_argument("--test-ratio",type=float,default=0.1)
    p.add_argument("--split-method",choices=["auto","sequential","random","stratified"],default="auto")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--cutoff",type=float,default=5.0)
    p.add_argument("--graph-samples",type=int,default=3)
    p.add_argument("--no-mattersim-tools",action="store_true")
    p.add_argument("--audit-json", type=Path,
                   help="Attach the conversion evidence from audit_labels.py for this source")
    a=p.parse_args()
    audit = None
    if a.audit_json is not None:
        try:
            audit = source_label_audit(a.audit_json, _sha256(Path(a.input)))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            p.error(f"invalid label audit: {exc}")
    report=prepare_dataset(a.input,a.out_dir,
        (a.train_ratio,a.valid_ratio,a.test_ratio),a.split_method,a.seed,
        a.cutoff,a.graph_samples,not a.no_mattersim_tools)
    if audit is not None:
        write_label_audit(report, a.out_dir, audit)
    summary={k:v for k,v in report.items() if k!="splits"}
    summary["splits"]={k:v["count"] for k,v in report["splits"].items()}
    print(json.dumps(summary,indent=2))
    print(f"wrote={a.out_dir}/train.extxyz,{a.out_dir}/valid.extxyz,{a.out_dir}/test.extxyz")
if __name__=="__main__": main()
