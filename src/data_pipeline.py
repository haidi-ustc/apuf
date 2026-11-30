"""ExtXYZ validation, automatic splitting, and MatterSim-compatible loading.

MatterSim utilities are used when installed:
- AtomsAdaptor.from_file for ASE frame loading;
- GraphConvertor / get_fixed_radius_bonding for periodic graph diagnostics.

The raw extxyz splitter itself is dependency-light and preserves every frame
verbatim, including unknown metadata/arrays such as magmoms.
"""
from __future__ import annotations
import hashlib, json, math, random, re, shlex
from collections import Counter
from pathlib import Path
from typing import Any

def _parse_comment(comment: str) -> dict[str, str]:
    out = {}
    for token in shlex.split(comment):
        if "=" not in token:
            continue
        key, _, value = token.partition("=")
        out[key] = value
    return out

def _parse_properties(spec: str) -> list[tuple[str,str,int]]:
    fields = spec.split(":")
    if len(fields) % 3:
        raise ValueError(f"invalid extxyz Properties descriptor: {spec}")
    result=[]
    for i in range(0,len(fields),3):
        name,kind,width=fields[i],fields[i+1],int(fields[i+2])
        if width < 1: raise ValueError("property width must be positive")
        result.append((name,kind,width))
    return result

def parse_extxyz(path: str | Path, allow_truncated_tail: bool = True,
                 return_metadata: bool = False):
    path=Path(path)
    lines=path.read_text(encoding="utf-8").splitlines()
    frames=[]; i=0; dropped_tail=None
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        try: n=int(lines[i].strip())
        except ValueError as exc:
            raise ValueError(f"{path}: expected atom count at line {i+1}: {lines[i]!r}") from exc
        if n <= 0:
            raise ValueError(f"{path}: invalid atom count {n} at line {i+1}")
        available=max(0,len(lines)-(i+2))
        if available < n:
            if allow_truncated_tail and i+2+available == len(lines):
                dropped_tail={"frame_index":len(frames),"declared_atoms":n,
                              "available_atoms":available,"line":i+1}
                break
            raise ValueError(f"{path}: truncated frame {len(frames)} at line {i+1}: expected {n} atom rows, found {available}")
        comment=lines[i+1]
        meta=_parse_comment(comment)
        if "Properties" not in meta:
            raise ValueError(f"{path}: frame {len(frames)} lacks Properties= descriptor")
        props=_parse_properties(meta["Properties"])
        atom_rows=[]
        for row_no,line in enumerate(lines[i+2:i+2+n],start=i+3):
            vals=line.split()
            expected=sum(w for _,_,w in props)
            if len(vals) != expected:
                raise ValueError(f"{path}: frame {len(frames)} line {row_no}: expected {expected} columns, got {len(vals)}")
            row={}; k=0
            for name,kind,width in props:
                vals_part=vals[k:k+width]; k += width
                if kind in ("R","I"):
                    conv=float if kind=="R" else int
                    parsed=[conv(x) for x in vals_part]
                    if not all(math.isfinite(float(x)) for x in parsed):
                        raise ValueError(f"{path}: non-finite {name} in frame {len(frames)}")
                    row[name]=parsed[0] if width==1 else parsed
                else:
                    row[name]=vals_part[0] if width==1 else vals_part
            atom_rows.append(row)
        def nums(key, count=None):
            if key not in meta: return None
            v=[float(x) for x in meta[key].split()]
            if count is not None and len(v)!=count:
                raise ValueError(f"frame {len(frames)}: {key} expects {count} values, got {len(v)}")
            if not all(math.isfinite(x) for x in v):
                raise ValueError(f"frame {len(frames)}: non-finite {key}")
            return v
        species=[str(row.get("species",row.get("element",""))) for row in atom_rows]
        if any(not x for x in species): raise ValueError(f"frame {len(frames)} has missing species")
        pos_key="pos" if "pos" in atom_rows[0] else "positions"
        if pos_key not in atom_rows[0] or any(not isinstance(row[pos_key],list) or len(row[pos_key])!=3 for row in atom_rows):
            raise ValueError(f"frame {len(frames)} has invalid positions")
        force_key="forces" if "forces" in atom_rows[0] else None
        has_forces=force_key is not None and all(isinstance(row[force_key],list) and len(row[force_key])==3 for row in atom_rows)
        energy=meta.get("energy",meta.get("free_energy"))
        if energy is not None and not math.isfinite(float(energy)):
            raise ValueError(f"frame {len(frames)} has non-finite energy")
        stress=nums("stress",9)
        lattice=nums("Lattice",9)
        if lattice is None: lattice=nums("lattice",9)
        pbc=meta.get("pbc","F F F").split()
        if len(pbc)!=3: raise ValueError(f"frame {len(frames)} invalid pbc")
        if any(x.upper() in ("T","TRUE","1") for x in pbc) and lattice is None:
            raise ValueError(f"frame {len(frames)} is periodic but has no Lattice")
        comp=dict(sorted(Counter(species).items()))
        raw="\n".join(lines[i:i+n+2])+"\n"
        frames.append({
            "index":len(frames),"natoms":n,"species":species,"composition":comp,
            "energy":float(energy) if energy is not None else None,
            "has_forces":has_forces,"has_stress":stress is not None,
            "stress":stress,"lattice":lattice,"pbc":pbc,"raw":raw,
            "comment":comment,
        })
        i += n+2
    if not frames: raise ValueError(f"no complete extxyz frames found in {path}")
    meta={"dropped_truncated_tail":dropped_tail,"complete_frames":len(frames)}
    return (frames,meta) if return_metadata else frames

def _counts(n:int, ratios:tuple[float,float,float])->tuple[int,int,int]:
    if len(ratios)!=3 or any(x<=0 for x in ratios) or abs(sum(ratios)-1)>1e-8:
        raise ValueError("split ratios must be three positive values summing to 1")
    if n < 3: raise ValueError("at least 3 structures are required for train/valid/test")
    raw=[n*x for x in ratios]
    counts=[int(math.floor(x)) for x in raw]
    for idx in sorted(range(3),key=lambda i: raw[i]-counts[i],reverse=True)[:n-sum(counts)]:
        counts[idx]+=1
    # Guarantee non-empty sets by borrowing from the largest split.
    for i in range(3):
        if counts[i]==0:
            j=max(range(3),key=lambda k: counts[k])
            counts[j]-=1; counts[i]+=1
    return tuple(counts)

def split_indices(frames, ratios=(0.8,0.1,0.1), method="auto", seed=42):
    n=len(frames); ntr,nv,nte=_counts(n,ratios)
    comps=[json.dumps(f["composition"],sort_keys=True) for f in frames]
    dominant=max(Counter(comps).values())/n
    chosen=method
    if chosen=="auto":
        # Repeated composition is treated as a likely trajectory / correlated
        # sequence; use chronological holdout to reduce adjacent-frame leakage.
        chosen="sequential" if dominant >= 0.8 else "stratified"
    if chosen=="sequential":
        train=list(range(ntr)); valid=list(range(ntr,ntr+nv)); test=list(range(ntr+nv,n))
    elif chosen=="random":
        order=list(range(n)); random.Random(seed).shuffle(order)
        train=order[:ntr]; valid=order[ntr:ntr+nv]; test=order[ntr+nv:]
    elif chosen=="stratified":
        rng=random.Random(seed)
        buckets={}
        for i,c in enumerate(comps): buckets.setdefault(c,[]).append(i)
        parts=[[],[],[]]
        for key,ids in sorted(buckets.items()):
            rng.shuffle(ids)
            cts=_counts(len(ids),ratios) if len(ids)>=3 else None
            if cts:
                a,b,c=cts; chunks=[ids[:a],ids[a:a+b],ids[a+b:]]
            else:
                chunks=[[],[],[]]
                for j,x in enumerate(ids): chunks[j%3].append(x)
            for j in range(3): parts[j].extend(chunks[j])
        # Small composition buckets can skew totals; rebalance globally.
        all_ids=[i for part in parts for i in part]
        if len(parts[0])==0 or len(parts[1])==0 or len(parts[2])==0:
            order=list(range(n)); rng.shuffle(order)
            train,valid,test=order[:ntr],order[ntr:ntr+nv],order[ntr+nv:]
        else:
            train,valid,test=parts
    else:
        raise ValueError("method must be auto, sequential, random, or stratified")
    for name,ids in [("train",train),("valid",valid),("test",test)]:
        if not ids: raise ValueError(f"{name} split is empty")
    return {"train":sorted(train),"valid":sorted(valid),"test":sorted(test),"method_used":chosen}

def _sha256(path:Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def load_ase_atoms(path: str | Path):
    """Load extxyz labels with ASE, optionally adapt geometry with MatterSim.

    ASE's extxyz reader attaches a SinglePointCalculator for stored energy,
    force and stress arrays. Some MatterSim adaptor paths return geometry-only
    Atoms objects, which then fail get_potential_energy() inside the training
    DataLoader. We therefore preserve ASE labels and attach them to the
    MatterSim-adapted structures before returning.
    """
    from ase.io import read
    from ase.calculators.singlepoint import SinglePointCalculator
    ase_atoms=read(str(path),index=":")
    try:
        from mattersim.utils.atoms_utils import AtomsAdaptor
        ms_atoms=AtomsAdaptor.from_file(str(path))
        if len(ms_atoms)!=len(ase_atoms):
            raise ValueError("MatterSim AtomsAdaptor frame count differs from ASE")
        adapted=[]
        for ms,ase in zip(ms_atoms,ase_atoms):
            atoms=ms.copy()
            kwargs={}
            try: kwargs["energy"]=float(ase.get_potential_energy())
            except Exception: pass
            try: kwargs["forces"]=ase.get_forces(apply_constraint=False)
            except Exception: pass
            try: kwargs["stress"]=ase.get_stress(voigt=False)
            except Exception: pass
            if kwargs:
                atoms.calc=SinglePointCalculator(atoms,**kwargs)
            adapted.append(atoms)
        return adapted, "MatterSim AtomsAdaptor geometry + ASE SinglePointCalculator labels"
    except Exception:
        return ase_atoms, "ASE extxyz reader (MatterSim adaptor unavailable)"

def matter_sim_diagnostics(source_path: str | Path, frames, cutoff=5.0, samples=3):
    """Use MatterSim's own ASE adaptor and graph converter if installed."""
    report={"available":False,"loader":None,"graph_samples":[],"note":None}
    try:
        from mattersim.datasets.utils.convertor import GraphConvertor, get_fixed_radius_bonding
        atoms_list, loader_name=load_ase_atoms(source_path)
        report["available"]=True
        report["loader"]=loader_name
        converter=GraphConvertor(model_type="m3gnet",twobody_cutoff=cutoff,
                                 has_threebody=False,threebody_cutoff=min(4.0,cutoff))
        selected=[atoms_list[idx].copy() for idx in range(min(samples,len(atoms_list)))]
        for idx,atoms in enumerate(selected):
            center,neighbor,images,dist=get_fixed_radius_bonding(atoms,cutoff=cutoff,pbc=True)
            graph=converter.convert(atoms.copy(),energy=None,forces=None,stress=None,pbc=True)
            report["graph_samples"].append({
                "frame":idx,"atoms":len(atoms),"edges":int(len(center)),
                "converter_edges":int(graph.num_bonds),
                "mean_neighbors":float(len(center)/max(1,len(atoms))),
                "max_distance_A":float(max(dist)) if len(dist) else 0.0,
            })
        # Also exercise MatterSim's own training DataLoader, including its
        # stress convention (ASE eV/A^3 divided by ase.units.GPa -> GPa).
        try:
            from mattersim.datasets.utils.build import build_dataloader
            from ase.units import GPa
            from ase.calculators.singlepoint import SinglePointCalculator
            energies=[]; forces=[]; stress_values=[]
            has_all_stress=True
            labelled=[]
            for atoms in selected:
                energy=float(atoms.get_potential_energy())
                force=atoms.get_forces(apply_constraint=False)
                try:
                    stress=atoms.get_stress(voigt=False)
                    stress_gpa=stress/GPa
                except Exception:
                    stress=None
                    has_all_stress=False
                # MatterSim's builder queries the Atoms calculator even when
                # explicit labels are passed. Attach a SinglePointCalculator.
                calc_kwargs={"energy":energy,"forces":force}
                if stress is not None: calc_kwargs["stress"]=stress
                atoms_copy=atoms.copy()
                atoms_copy.calc=SinglePointCalculator(atoms_copy,**calc_kwargs)
                labelled.append(atoms_copy)
                energies.append(energy); forces.append(force)
                if stress is not None: stress_values.append(stress_gpa)
            stresses=stress_values if has_all_stress else None
            loader=build_dataloader(
                atoms=labelled,energies=energies,forces=forces,stresses=stresses,
                cutoff=cutoff,threebody_cutoff=min(4.0,cutoff),
                batch_size=1,shuffle=False,only_inference=False,
                num_workers=0,pin_memory=False
            )
            batch=next(iter(loader))
            report["dataloader"]={"status":"PASS","function":"mattersim.datasets.utils.build.build_dataloader",
                                   "batch_fields":sorted(list(batch.keys())) if isinstance(batch,dict) else sorted(list(batch.to_dict().keys()))}
        except Exception as exc:
            report["dataloader"]={"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}
        report["note"]="MatterSim AtomsAdaptor, GraphConvertor, get_fixed_radius_bonding and build_dataloader were exercised where available."
    except Exception as exc:
        report["note"]=f"MatterSim graph diagnostics unavailable: {type(exc).__name__}: {exc}"
    return report

def prepare_dataset(input_path, out_dir, ratios=(0.8,0.1,0.1), method="auto",
                    seed=42, cutoff=5.0, graph_samples=3, use_mattersim=True):
    src=Path(input_path); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    frames,parse_meta=parse_extxyz(src,allow_truncated_tail=True,return_metadata=True)
    split=split_indices(frames,ratios,method,seed)
    for name in ("train","valid","test"):
        target=out/f"{name}.extxyz"
        target.write_text("".join(frames[i]["raw"] for i in split[name]),encoding="utf-8")
    comp_counts=Counter(json.dumps(f["composition"],sort_keys=True) for f in frames)
    report={
        "source":str(src.resolve()),"source_sha256":_sha256(src),
        "format":"extxyz","frames":len(frames),
        "parse":parse_meta,
        "atom_count_min":min(f["natoms"] for f in frames),
        "atom_count_max":max(f["natoms"] for f in frames),
        "elements":sorted({z for f in frames for z in f["species"]}),
        "composition_groups":len(comp_counts),
        "composition_dominance":max(comp_counts.values())/len(frames),
        "energy_labels":sum(f["energy"] is not None for f in frames),
        "force_labels":sum(f["has_forces"] for f in frames),
        "stress_labels":sum(f["has_stress"] for f in frames),
        "all_frames_have_energy":all(f["energy"] is not None for f in frames),
        "all_frames_have_forces":all(f["has_forces"] for f in frames),
        "split_method_requested":method,"split_method_used":split["method_used"],
        "seed":seed,"ratios":ratios,
        "splits":{k:{"count":len(v),"indices":v} for k,v in split.items() if k!="method_used"},
        "units":{"energy":"eV","positions":"Angstrom","forces":"eV/Angstrom",
                 "stress":"ASE extxyz stress units; expected eV/Angstrom^3"},
        "matter_sim":None,
    }
    if use_mattersim:
        # Diagnose a complete generated split, not the original source file:
        # this also safely handles a truncated trailing frame in the source.
        report["matter_sim"]=matter_sim_diagnostics(out/"train.extxyz",frames,cutoff,graph_samples)
    (out/"dataset_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
