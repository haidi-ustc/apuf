from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))

import argparse, json
from src.data_pipeline import prepare_dataset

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
    a=p.parse_args()
    report=prepare_dataset(a.input,a.out_dir,
        (a.train_ratio,a.valid_ratio,a.test_ratio),a.split_method,a.seed,
        a.cutoff,a.graph_samples,not a.no_mattersim_tools)
    summary={k:v for k,v in report.items() if k!="splits"}
    summary["splits"]={k:v["count"] for k,v in report["splits"].items()}
    print(json.dumps(summary,indent=2))
    print(f"wrote={a.out_dir}/train.extxyz,{a.out_dir}/valid.extxyz,{a.out_dir}/test.extxyz")
if __name__=="__main__": main()
