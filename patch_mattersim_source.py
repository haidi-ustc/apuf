#!/usr/bin/env python3
"""Apply a minimal, documented fix to the supplied MatterSim fine-tune loader."""
from pathlib import Path
import argparse

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",required=True)
    a=ap.parse_args()
    p=Path(a.source)/"src/mattersim/training/finetune_mattersim.py"
    text=p.read_text(encoding="utf-8")
    wrong='atoms_val = AtomsAdaptor.from_file(filename=args.train_data_path)'
    right='atoms_val = AtomsAdaptor.from_file(filename=args.valid_data_path)'
    if wrong in text:
        text=text.replace(wrong,right)
        p.write_text(text,encoding="utf-8")
        status="PATCHED"
    elif right in text:
        status="ALREADY_PATCHED"
    else:
        raise SystemExit("Expected MatterSim validation-loader line was not found; refusing an unverified patch.")
    report=Path(a.source)/"APUF_LOCAL_PATCHES.md"
    report.write_text(
        "# Local MatterSim compatibility patch\n\n"
        f"- finetune_mattersim.py validation loader: **{status}**\n"
        "- Reason: the supplied source used train_data_path when loading valid_data_path. "
        "This one-line correction ensures validation metrics use the validation split.\n",
        encoding="utf-8"
    )
    print(status, p)

if __name__=="__main__": main()
