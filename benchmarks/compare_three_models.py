#!/usr/bin/env python3
"""Run APUF, MatterSim-M3GNet and CHGNet from scratch on one shared split/budget.

Each framework runs in its own Python environment if requested. Runs are
sequential on the same selected device to avoid GPU contention.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from tools.provenance import run_provenance  # noqa: E402
GPA=160.21766208


def run_command(label, python, command, cwd, log_path):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    full=[python]+command
    print(f"[RUN:{label}] "+" ".join(map(str,full)),flush=True)
    start=time.perf_counter()
    with log_path.open("w",encoding="utf-8") as f:
        proc=subprocess.run(full,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,text=True)
    elapsed=time.perf_counter()-start
    if proc.returncode:
        raise RuntimeError(f"{label} failed ({proc.returncode}); inspect {log_path}")
    print(f"[DONE:{label}] wall={elapsed:.1f}s log={log_path}",flush=True)
    return elapsed


def read_json(path):
    p=Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def normalize_row(name, params, wall, metrics, details):
    stress=metrics.get("stress_mae_eV_A3")
    stress_gpa=metrics.get("stress_mae_GPa")
    if stress_gpa is None and stress is not None:
        stress_gpa=stress*GPA
    return {
        "model":name,"parameters":params,"train_wall_seconds":wall,
        "energy_mae_eV_atom":metrics.get("energy_mae_eV_atom"),
        "force_mae_eV_A":metrics.get("force_mae_eV_A"),
        "stress_mae_eV_A3":stress,"stress_mae_GPa":stress_gpa,
        "details":details,
    }


def build_parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",required=True)
    ap.add_argument("--valid",required=True)
    ap.add_argument("--test",default=None,
                    help="fixed test split; omit for a sealed screening run (APUF only: requires "
                         "--skip-mattersim and --skip-chgnet, and no test file is passed to the trainer)")
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--max-steps-per-epoch",type=int,default=1000)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--lr",type=float,default=5e-4,
                    help="shared initial learning rate; optimizer/scheduler types remain framework-native")
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    ap.add_argument("--out-dir",default="results/compare_three")
    ap.add_argument("--python-apuf",default=sys.executable)
    ap.add_argument("--python-mattersim",default=sys.executable)
    ap.add_argument("--python-chgnet",default=sys.executable)
    ap.add_argument("--skip-apuf",action="store_true")
    ap.add_argument("--skip-mattersim",action="store_true")
    ap.add_argument("--skip-chgnet",action="store_true")
    ap.add_argument("--neighbor-skin",type=float,default=0.5)
    ap.add_argument("--common-force-weight",type=float,default=1.0,
                    help="force loss weight forwarded to all three models")
    ap.add_argument("--common-stress-weight",type=float,default=0.1,
                    help="stress loss weight (GPa^2 MSE) forwarded to all three models; with "
                         "--stress-weight-calibrated it is the reference-loss weight lambda_S")
    ap.add_argument("--stress-weight-calibrated",default=None,
                    help="results/s24/calibration.json from tools/criterion_conformance.py merge: "
                         "each model gets the stress weight at which its own criterion's stress term "
                         "equals the reference term at --common-stress-weight (s24 I3). Each model "
                         "still trains in its own loop with its own optimizer, scheduler, clip and EMA.")
    ap.add_argument("--apuf-grad-clip",type=float,default=1.0)
    ap.add_argument("--apuf-hidden",type=int,default=64)
    ap.add_argument("--apuf-rank",type=int,default=8)
    ap.add_argument("--apuf-radial-channels",type=int,default=4)
    ap.add_argument("--apuf-angular-species-rank",type=int,default=4,
                    help="forwarded as train_apuf.py --angular-species-rank (trainer default 4)")
    ap.add_argument("--apuf-cutoff",type=float,default=5.0,
                    help="forwarded as train_apuf.py --cutoff (trainer default 5.0)")
    ap.add_argument("--apuf-envelope-decay",type=float,default=None,
                    help="forwarded as train_apuf.py --envelope-decay when given (trainer default 2.0)")
    ap.add_argument("--mattersim-units",type=int,default=36)
    ap.add_argument("--chgnet-dim",type=int,default=40)
    ap.add_argument("--chgnet-n-conv",type=int,default=2)
    return ap


def _stress_weight(a, framework, stress_weight):
    if stress_weight is not None:
        return stress_weight
    weights=getattr(a,"_calibrated_stress_weights",None) or {}
    return weights.get(framework,a.common_stress_weight)


def apuf_command(a, train, valid, test, ckpt, stress_weight=None):
    """train_apuf.py argv. Every architecture and loss flag is explicit so the run JSON
    reproduces the row; the forwarded defaults equal train_apuf.py's own defaults."""
    cmd=[str(ROOT/"train_apuf.py"),"--train",str(train),"--valid",str(valid)]
    if test is not None:
        cmd+=["--test",str(test)]
    cmd+=[
        "--epochs",str(a.epochs),"--max-steps-per-epoch",str(a.max_steps_per_epoch),
        "--lr",str(a.lr),"--batch-size",str(a.batch_size),"--seed",str(a.seed),"--device",a.device,
        "--hidden",str(a.apuf_hidden),"--rank",str(a.apuf_rank),
        "--radial-channels",str(a.apuf_radial_channels),
        "--angular-species-rank",str(a.apuf_angular_species_rank),
        "--cutoff",str(a.apuf_cutoff),
        "--lambda-energy","1.0","--lambda-force",str(a.common_force_weight),
        "--lambda-stress",str(_stress_weight(a,"apuf",stress_weight)),"--stress-loss-unit","GPa",
        "--stress-per-batch",str(a.batch_size),"--grad-clip",str(a.apuf_grad_clip),
        "--tf32","off","--neighbor-backend","sparse","--neighbor-skin",str(a.neighbor_skin),
        "--out",str(ckpt),
    ]
    if getattr(a,"apuf_envelope_decay",None) is not None:
        cmd+=["--envelope-decay",str(a.apuf_envelope_decay)]
    return cmd


def mattersim_command(a, train, valid, test, out, stress_weight=None):
    return [
        str(ROOT/"benchmarks/compare_mattersim_scratch.py"),
        "--train",str(train),"--valid",str(valid),"--test",str(test),
        "--epochs",str(a.epochs),"--max-steps",str(a.max_steps_per_epoch),
        "--lr",str(a.lr),"--batch-size",str(a.batch_size),"--seed",str(a.seed),"--device",a.device,
        "--units",str(a.mattersim_units),
        "--force-loss-ratio",str(a.common_force_weight),
        "--stress-loss-ratio",str(_stress_weight(a,"mattersim",stress_weight)),
        "--out",str(out),
        "--save-checkpoint",str(Path(out).with_name("mattersim_best.pt")),
    ]


def chgnet_command(a, train, valid, test, out, stress_weight=None):
    return [
        str(ROOT/"benchmarks/compare_chgnet_scratch.py"),
        "--train",str(train),"--valid",str(valid),"--test",str(test),
        "--epochs",str(a.epochs),"--max-steps-per-epoch",str(a.max_steps_per_epoch),
        "--lr",str(a.lr),"--batch-size",str(a.batch_size),"--seed",str(a.seed),"--device",a.device,
        "--dim",str(a.chgnet_dim),"--n-conv",str(a.chgnet_n_conv),
        "--force-loss-ratio",str(a.common_force_weight),
        "--stress-loss-ratio",str(_stress_weight(a,"chgnet",stress_weight)),
        "--out",str(out),
        "--save-checkpoint",str(Path(out).with_name("chgnet_best.pt")),
    ]


def objective_calibration(a):
    """Per-framework stress weights from --stress-weight-calibrated (None: nominal weights).

    Returns {framework: record}; also stores {framework: weight} on a._calibrated_stress_weights.
    A framework whose stress term is not steerable by its weight stops the run: the custom-loop
    fallback needs a separate decision (s24 driver scope decision)."""
    a._calibrated_stress_weights={}
    if not a.stress_weight_calibrated:
        return {name:{"status":"nominal weights, objective not calibrated",
                      "stress_weight":a.common_stress_weight}
                for name in ("apuf","mattersim","chgnet")}
    from tools.criterion_conformance import stress_weight_for
    calibration=read_json(a.stress_weight_calibrated)
    records={}
    for name in ("apuf","mattersim","chgnet"):
        if getattr(a,"skip_"+name):
            continue
        weight=stress_weight_for(calibration,name,a.common_stress_weight)
        entry=calibration["frameworks"][name]
        a._calibrated_stress_weights[name]=weight
        records[name]={"status":"objective: "+entry["status"],
                       "reference_lambda_stress":a.common_stress_weight,
                       "nominal_stress_weight":a.common_stress_weight,
                       "calibrated_stress_weight":weight,
                       "stress_factor":entry["stress_factor"],
                       "terms_varying_with_batch":entry.get("terms_varying_with_batch",[]),
                       "term_ratios":entry.get("terms")}
    return records


def _sha256(path):
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def main(argv=None):
    ap=build_parser()
    a=ap.parse_args(argv)
    if a.epochs<1 or a.batch_size<1 or a.max_steps_per_epoch<0:
        ap.error("epochs/batch-size must be >=1 and max-steps-per-epoch >=0")
    if min(a.common_force_weight,a.common_stress_weight)<0:
        ap.error("loss weights must be non-negative")
    if a.test is None and not (a.skip_mattersim and a.skip_chgnet):
        ap.error("without --test only APUF can run (pass --skip-mattersim --skip-chgnet); "
                 "the comparator scripts always score a test file")

    calibration=objective_calibration(a)
    out=Path(a.out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    train=Path(a.train).resolve(); valid=Path(a.valid).resolve()
    test=Path(a.test).resolve() if a.test is not None else None
    for p in (train,valid,test):
        if p is not None and not p.exists(): raise FileNotFoundError(p)
    steps=a.max_steps_per_epoch
    common={
        "energy":1.0,"force":a.common_force_weight,
        "stress":a.common_stress_weight,"stress_unit":"GPa",
        "criterion":"MSE","energy_unit":"eV/atom",
        "force_unit":"eV/A","stress_metric_unit":"eV/A^3 and GPa",
        "stress_supervision":"all labelled structures in every batch",
    }
    rows=[]; timings={}; commands={}

    if not a.skip_apuf:
        apuf_dir=out/"apuf"; apuf_dir.mkdir(exist_ok=True)
        ckpt=apuf_dir/"apuf.pt"
        cmd=apuf_command(a,train,valid,test,ckpt)
        commands["APUF-Invariant"]=[a.python_apuf]+cmd
        elapsed=run_command("APUF",a.python_apuf,cmd,ROOT,apuf_dir/"train.log")
        summary=read_json(apuf_dir/"training_timing.json")
        metrics=summary.get("test_metrics") or {}
        rows.append(normalize_row("APUF-Invariant",summary.get("parameters"),summary.get("training_wall_seconds",elapsed),metrics,
                                  {"summary":str(apuf_dir/"training_timing.json"),
                                   "loss_profile":common,"tf32":"off","neighbor":"sparse",
                                   "checkpoint":{"path":str(ckpt),"sha256":_sha256(ckpt)},
                                   "architecture":{"hidden":a.apuf_hidden,"rank":a.apuf_rank,
                                                   "radial_channels":a.apuf_radial_channels,
                                                   "angular_species_rank":a.apuf_angular_species_rank,
                                                   "cutoff":a.apuf_cutoff},
                                   "grad_clip":a.apuf_grad_clip,
                                   "test_sealed":test is None,
                                   "objective":calibration.get("apuf"),
                                   "checkpoint_selection":"APUF normalized E/F/S validation score"}))
        timings["apuf_process_wall_seconds"]=elapsed

    if not a.skip_mattersim:
        ms_out=out/"mattersim.json"
        cmd=mattersim_command(a,train,valid,test,ms_out)
        commands["MatterSim M3GNet (scratch)"]=[a.python_mattersim]+cmd
        elapsed=run_command("MatterSim-M3GNet",a.python_mattersim,cmd,ROOT,out/"mattersim.log")
        result=read_json(ms_out)
        rows.append(normalize_row("MatterSim M3GNet (scratch)",result.get("parameters"),
                                  result.get("train_wall_seconds",elapsed),result.get("test_metrics",{}),
                                  {"result":str(ms_out),"loss_profile":common,
                                   "normalizer":result.get("config",{}).get("normalize"),
                                   "force_rms_normalization":result.get("config",{}).get("force_rms_normalization"),
                                   "objective":calibration.get("mattersim"),
                                   "checkpoint":result.get("checkpoint"),
                                   "checkpoint_selection":result.get("selection","lowest MatterSim val_loss, EMA weights")}))
        timings["mattersim_process_wall_seconds"]=elapsed

    if not a.skip_chgnet:
        ch_out=out/"chgnet.json"
        cmd=chgnet_command(a,train,valid,test,ch_out)
        commands["CHGNet (scratch)"]=[a.python_chgnet]+cmd
        elapsed=run_command("CHGNet",a.python_chgnet,cmd,ROOT,out/"chgnet.log")
        result=read_json(ch_out)
        rows.append(normalize_row("CHGNet (scratch)",result.get("parameters"),
                                  result.get("wall_seconds"),result.get("test",{}),
                                  {"result":str(ch_out),"loss_profile":common,
                                   "atomref":result.get("atomref"),
                                   "objective":calibration.get("chgnet"),
                                   "checkpoint":result.get("checkpoint"),
                                   "checkpoint_selection":"lowest CHGNet validation energy MAE (bestE)"}))
        timings["chgnet_process_wall_seconds"]=elapsed

    report={
        "protocol":"three-framework-from-scratch-common-unit-loss-v1",
        "data":{"train":str(train),"valid":str(valid),"test":None if test is None else str(test)},
        "test_sealed":test is None,
        "harness_args":{k:(str(v) if isinstance(v,Path) else v) for k,v in sorted(vars(a).items())},
        "commands":commands,
        "budget":{"epochs":a.epochs,"max_steps_per_epoch":steps,
                  "batch_size":a.batch_size,"seed":a.seed,"device":a.device,
                  "initial_learning_rate":a.lr},
        "common_loss_profile":common,
        "objective_calibration":{"source":a.stress_weight_calibrated,"per_model":calibration},
        "rows":rows,"process_wall_seconds":timings,
        "provenance":run_provenance(device=a.device,argv=argv),
        "comparability_notes":[
            "All frameworks use MSE with energy per atom, forces in eV/A, and stress optimization in GPa^2.",
            "APUF converts its eV/A^3 stress residual to GPa before applying lambda_stress; test metrics remain in both eV/A^3 and GPa.",
            "APUF stress_per_batch equals batch_size, so every labelled structure in each batch contributes stress loss.",
            "TF32 matmul is disabled in all three comparison subprocesses.",
            "MatterSim uses train-only elemental energy shift; force RMS scaling is disabled by default in this common profile. Enable --normalize-forces only for a native-normalizer ablation.",
            "CHGNet AtomRef is fitted by linear composition regression on the train split only.",
            "Optimizer, scheduler, EMA, gradient clipping and internal architecture differ by framework; this is a controlled common-loss comparison, not an identical optimizer implementation.",
            "All three scripts evaluate the same fixed test extxyz split. Never use test metrics for checkpoint or hyperparameter selection.",
            "Run each framework in its own Python environment with --python-apuf/--python-mattersim/--python-chgnet when dependency versions conflict.",
        ],
    }
    report_path=out/"three_model_comparison.json"
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nMODEL | PARAMS | TRAIN_S | E_MAE(eV/atom) | F_MAE(eV/A) | S_MAE(GPa)")
    def fmt(value, spec):
        return "n/a" if value is None else format(value, spec)
    for r in rows:
        print(f"{r['model']} | {r['parameters']} | {fmt(r['train_wall_seconds'],'.1f')} | "
              f"{fmt(r['energy_mae_eV_atom'],'.6g')} | {fmt(r['force_mae_eV_A'],'.6g')} | "
              f"{fmt(r['stress_mae_GPa'],'.6g')}")
    print(f"[REPORT] {report_path}")
    return report


if __name__=="__main__":
    main()
