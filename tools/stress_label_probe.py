#!/usr/bin/env python3
"""Label self-consistency probe on the stiff stress tail (stage s24 V3; labels only, no model).

Question: are the stress labels of the stiffest frames consistent with their own energies and
forces, to better than the model's stress error? If not, architecture work cannot be judged
on them until the labels are settled.

(a) symmetry. For every stress-labelled frame, asym = max_ij |σ_ij − σ_ji| against the
    precision of the exported numbers (half a unit in the last printed decimal of the
    stress string in the extxyz header). A frame is flagged when asym > 2 × that precision.

(b) energy–volume consistency on near-duplicates. Pairs (1, 2): same ordered species list,
    fully periodic, min_rel_dv ≤ |V2 − V1| / V1 ≤ max_rel_dv (exact duplicates and exact
    supercell pairs are excluded: the first by the lower bound, the second because N differs),
    and every atom within --max-disp Å of its affinely mapped partner. Along the straight path
    in (fractional coordinates s, cell h), with ASE stress σ = (1/V) ∂E/∂ε and
    dε = h⁻¹ dh (rows are lattice vectors, r = s h):

      dE = V σ : sym(h⁻¹ dh) − Σ_i F_i · (ds_i h)

    The trapezoid rule with the two endpoint labels gives a second-order prediction

      ΔE_pred = ½[V1 σ1 : sym(h1⁻¹ Δh) + V2 σ2 : sym(h2⁻¹ Δh)] − ½ Σ_i [F1_i·(Δs_i h1) + F2_i·(Δs_i h2)]

    and the residual δ = ΔE_label − ΔE_pred (eV). The trapezoid's own error is third order in
    the step (∝ Δ³; measured on EMT Cu: 5e-3 eV at 2 % strain, 6e-6 eV at 0.2 %), so δσ_h is
    also reported in |ΔV|/V bins: path error shrinks like Δ² as ΔV → 0, while label noise
    (energy, force or stress inconsistent with each other) does not shrink and grows as
    1/ΔV for a fixed energy noise. Read the smallest well-populated bin. Interpreted as an error of the stress trace,
    δσ_h = δ / ΔV (eV/Å³): a hydrostatic stress error δσ_h changes ΔE_pred by ≈ δσ_h ΔV.
    Equivalently, the finite-difference E–V slope after removing force and deviatoric work,
    slope_fd = (ΔE_label − W_force − W_dev) / ΔV, is compared with the labels' mean
    tr(σ)/3; their difference is δσ_h. Each pair also gets a precision floor from the exported
    decimals of energy, forces and stress.

(c) the distribution of δσ_h (median, p90, p99, max of |δσ_h|, signed mean) for pairs that
    touch the focus set (the --focus-top frames with N = --focus-natoms and the largest
    label |σ|_F) and for all other pairs. With --model-error-rms (e.g. the diagonal stress rms
    of the finalist), the report gives rms(δσ_h) / model error and flags "same order" when that
    ratio is ≥ 0.1 (within one order of magnitude) — the rule is fixed here, before any run.

  python tools/stress_label_probe.py --xyz data/train.extxyz data/valid.extxyz data/test.extxyz \\
      --focus-natoms 16 --focus-top 40 --model-error-rms 0.00516 --json-out results/s24/label_probe.json

Needs numpy and ASE (both on the GPU host and the CPU box). Python >= 3.9.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

GPA_PER_EV_A3 = 160.21766208
SAME_ORDER_RATIO = 0.1
REL_DV_BINS = (1e-4, 1e-3, 3e-3, 1e-2, float("inf"))
_NUMBER = re.compile(r"^[+-]?(\d*)\.?(\d*)(?:[eE]([+-]?\d+))?$")


# ------------------------------------------------------------------ precision of the export

def half_ulp(token):
    """Half a unit in the last printed decimal of a number token ("-0.0398" → 5e-5)."""
    m = _NUMBER.match(token.strip())
    if not m:
        return None
    decimals = len(m.group(2) or "")
    exponent = int(m.group(3) or 0)
    return 0.5 * 10.0 ** (exponent - decimals)


def header_precision(path):
    """Per frame: {"energy": half-ulp, "stress": max half-ulp, "force": max half-ulp,
    "stress_text": the nine printed stress values as 3×3, or None} from the raw extxyz text
    (None where absent). Stops at a truncated trailing frame, as ASE does. ASE symmetrises a
    nine-value stress when it reads it, so the symmetry check uses stress_text."""
    out = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    k = 0
    while k < len(lines):
        if not lines[k].strip():
            k += 1
            continue
        n = int(lines[k].split()[0])
        if k + 2 + n > len(lines):
            break
        header = lines[k + 1]
        entry = {"energy": None, "stress": None, "force": None, "stress_text": None}
        m = re.search(r'(?<![_\w])energy=([^\s"]+)', header)
        if m:
            entry["energy"] = half_ulp(m.group(1))
        m = re.search(r'stress="([^"]*)"', header)
        if m:
            tokens = m.group(1).split()
            ulps = [u for u in (half_ulp(t) for t in tokens) if u is not None]
            entry["stress"] = max(ulps) if ulps else None
            if len(tokens) == 9:
                values = [float(t) for t in tokens]
                entry["stress_text"] = [values[0:3], values[3:6], values[6:9]]
        m = re.search(r"Properties=(\S+)", header)
        if m:
            fields = m.group(1).split(":")
            column = 0
            for name, _kind, width in zip(fields[0::3], fields[1::3], fields[2::3]):
                if name == "forces":
                    ulps = []
                    for row in lines[k + 2:k + 2 + n]:
                        tokens = row.split()[column:column + int(width)]
                        ulps.extend(half_ulp(t) for t in tokens)
                    ulps = [u for u in ulps if u is not None]
                    entry["force"] = max(ulps) if ulps else None
                    break
                column += int(width)
        out.append(entry)
        k += 2 + n
    return out


# ------------------------------------------------------------------ frames

def load_frames(paths):
    """List of dicts with numpy arrays (float64) for frames that carry energy, forces and stress."""
    import numpy as np
    from ase.io import read
    frames = []
    for path in paths:
        precision = header_precision(path)
        atoms_list = read(str(path), index=f":{len(precision)}")   # complete frames only
        for index, atoms in enumerate(atoms_list):
            try:
                energy = float(atoms.get_potential_energy())
                forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
            except Exception:
                continue
            try:
                stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
            except Exception:
                stress = None
            meta = precision[index] if index < len(precision) else {}
            frames.append({
                "file": str(path), "index": index, "numbers": tuple(int(z) for z in atoms.numbers),
                "natoms": len(atoms), "pbc": tuple(bool(x) for x in atoms.pbc),
                "cell": np.asarray(atoms.cell.array, dtype=float),
                "positions": np.asarray(atoms.positions, dtype=float),
                "energy": energy, "forces": forces, "stress": stress,
                "stress_text": meta.get("stress_text"),
                "precision": {key: meta.get(key) for key in ("energy", "stress", "force")}})
    return frames


def volume(frame):
    import numpy as np
    return float(abs(np.linalg.det(frame["cell"])))


# ------------------------------------------------------------------ (a) symmetry

def symmetry_check(frames):
    """On the nine printed values; frames whose file stores six (Voigt) values are symmetric by
    construction and are counted as voigt_stored instead."""
    rows = []
    for k, f in enumerate(frames):
        if f["stress"] is None:
            continue
        s = f["stress_text"]
        if s is None:
            rows.append({"frame": k, "asym_eV_A3": None, "half_ulp_eV_A3": f["precision"]["stress"],
                         "voigt_stored": True, "flagged": False})
            continue
        asym = float(max(abs(s[i][j] - s[j][i]) for i in range(3) for j in range(3)))
        ulp = f["precision"]["stress"]
        rows.append({"frame": k, "asym_eV_A3": asym, "half_ulp_eV_A3": ulp, "voigt_stored": False,
                     "flagged": ulp is not None and asym > 2.0 * ulp})
    return rows


# ------------------------------------------------------------------ (b) pairs

def wrap(ds, pbc):
    import numpy as np
    out = ds.copy()
    for axis in range(3):
        if pbc[axis]:
            out[:, axis] -= np.round(out[:, axis])
    return out


def pair_residual(f1, f2):
    """Trapezoid prediction of ΔE along the straight (s, h) path and its residual."""
    import numpy as np
    h1, h2 = f1["cell"], f2["cell"]
    s1 = np.linalg.solve(h1.T, f1["positions"].T).T
    s2 = np.linalg.solve(h2.T, f2["positions"].T).T
    ds = wrap(s2 - s1, f1["pbc"])
    dh = h2 - h1
    v1, v2 = volume(f1), volume(f2)

    def sym(a):
        return 0.5 * (a + a.T)

    e1, e2 = sym(np.linalg.solve(h1, dh)), sym(np.linalg.solve(h2, dh))
    sig1, sig2 = f1["stress"], f2["stress"]
    w_stress = 0.5 * (v1 * float(np.sum(sig1 * e1)) + v2 * float(np.sum(sig2 * e2)))
    # Split the stress work into hydrostatic and deviatoric parts (diagnostic columns).
    def hyd(sig, e):
        return (np.trace(sig) / 3.0) * np.trace(e)
    w_hyd = 0.5 * (v1 * hyd(sig1, e1) + v2 * hyd(sig2, e2))
    w_dev = w_stress - w_hyd
    step1, step2 = ds @ h1, ds @ h2
    w_force = -0.5 * float(np.sum(f1["forces"] * step1) + np.sum(f2["forces"] * step2))
    de_label = f2["energy"] - f1["energy"]
    delta = de_label - (w_stress + w_force)
    dv = v2 - v1
    p1, p2 = f1["precision"], f2["precision"]

    def p(x):
        return 0.0 if x is None else x
    floor = (p(p1["energy"]) + p(p2["energy"])
             + 0.5 * (p(p1["force"]) + p(p2["force"])) * float(np.abs(step1).sum() + np.abs(step2).sum())
             + 0.5 * (p(p1["stress"]) * v1 * float(np.abs(e1).sum()) + p(p2["stress"]) * v2 * float(np.abs(e2).sum())))
    disp = float(np.linalg.norm(0.5 * (step1 + step2), axis=1).max())
    mean_trace = 0.5 * (np.trace(sig1) + np.trace(sig2)) / 3.0
    return {"dE_label_eV": de_label, "W_stress_eV": w_stress, "W_hydrostatic_eV": w_hyd,
            "W_deviatoric_eV": w_dev, "W_force_eV": w_force, "residual_eV": delta,
            "dV_A3": dv, "rel_dV": dv / v1, "max_displacement_A": disp,
            "slope_fd_eV_A3": (de_label - w_force - w_dev) / dv if dv else None,
            "label_mean_trace_over_3_eV_A3": float(mean_trace),
            "delta_sigma_h_eV_A3": delta / dv if dv else None,
            "precision_floor_eV": floor,
            "precision_floor_sigma_h_eV_A3": floor / abs(dv) if dv else None}


def find_pairs(frames, min_rel_dv, max_rel_dv, max_disp, max_pairs_per_frame):
    import numpy as np
    groups = {}
    for k, f in enumerate(frames):
        if f["stress"] is None or not all(f["pbc"]):
            continue
        groups.setdefault(f["numbers"], []).append(k)
    pairs = []
    for members in groups.values():
        members = sorted(members, key=lambda k: volume(frames[k]))
        vols = [volume(frames[k]) for k in members]
        for a in range(len(members)):
            candidates = []
            for b in range(a + 1, len(members)):
                rel = (vols[b] - vols[a]) / vols[a]
                if rel > max_rel_dv:
                    break
                if rel < min_rel_dv:
                    continue
                f1, f2 = frames[members[a]], frames[members[b]]
                s1 = np.linalg.solve(f1["cell"].T, f1["positions"].T).T
                s2 = np.linalg.solve(f2["cell"].T, f2["positions"].T).T
                disp = float(np.linalg.norm(wrap(s2 - s1, f1["pbc"]) @ f2["cell"], axis=1).max())
                if disp <= max_disp:
                    candidates.append((disp, members[b]))
            for disp, other in sorted(candidates)[:max_pairs_per_frame]:
                pairs.append((members[a], other))
    return pairs


# ------------------------------------------------------------------ (c) summaries

def _quantile(sorted_values, q):
    if not sorted_values:
        return None
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def distribution(values, stress_unit=False):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"count": 0}
    mags = sorted(abs(v) for v in vals)
    rms = math.sqrt(sum(v * v for v in vals) / len(vals))
    out = {"count": len(vals), "signed_mean": sum(vals) / len(vals), "rms": rms,
           "abs_p50": _quantile(mags, 0.5), "abs_p90": _quantile(mags, 0.9),
           "abs_p99": _quantile(mags, 0.99), "abs_max": mags[-1]}
    if stress_unit:
        out["rms_GPa"] = rms * GPA_PER_EV_A3
    return out


def focus_set(frames, natoms, top):
    import numpy as np
    candidates = [k for k, f in enumerate(frames) if f["stress"] is not None and
                  (natoms is None or f["natoms"] == natoms)]
    candidates.sort(key=lambda k: float(np.linalg.norm(frames[k]["stress"])), reverse=True)
    return candidates[:top]


def probe(frames, focus_natoms=16, focus_top=40, min_rel_dv=1e-4, max_rel_dv=0.01, max_disp=0.3,
          max_pairs_per_frame=3, model_error_rms=None):
    import numpy as np
    focus = set(focus_set(frames, focus_natoms, focus_top))
    sym = symmetry_check(frames)
    pairs = find_pairs(frames, min_rel_dv, max_rel_dv, max_disp, max_pairs_per_frame)
    rows = []
    for a, b in pairs:
        r = pair_residual(frames[a], frames[b])
        r.update(frame_1=a, frame_2=b, natoms=frames[a]["natoms"],
                 focus=a in focus or b in focus,
                 label_stress_norm_eV_A3=float(max(np.linalg.norm(frames[a]["stress"]),
                                                   np.linalg.norm(frames[b]["stress"]))))
        rows.append(r)

    def sym_summary(subset):
        sel = [s for s in sym if s["frame"] in subset] if subset is not None else sym
        return {"frames": len(sel), "flagged": sum(s["flagged"] for s in sel),
                "voigt_stored": sum(s["voigt_stored"] for s in sel),
                "asym": distribution([s["asym_eV_A3"] for s in sel], stress_unit=True),
                "half_ulp_max_eV_A3": max((s["half_ulp_eV_A3"] or 0.0) for s in sel) if sel else None}

    groups = {"focus": [r for r in rows if r["focus"]], "rest": [r for r in rows if not r["focus"]]}
    summary = {}
    for name, sel in groups.items():
        summary[name] = {
            "pairs": len(sel),
            "delta_sigma_h_eV_A3": distribution([r["delta_sigma_h_eV_A3"] for r in sel], stress_unit=True),
            "precision_floor_sigma_h_eV_A3": distribution([r["precision_floor_sigma_h_eV_A3"] for r in sel],
                                                          stress_unit=True),
            "pairs_above_precision_floor": sum(abs(r["residual_eV"]) > r["precision_floor_eV"] for r in sel),
            "residual_eV": distribution([r["residual_eV"] for r in sel]),
            "rel_dV": distribution([r["rel_dV"] for r in sel]),
            "max_displacement_A": distribution([r["max_displacement_A"] for r in sel]),
            "delta_sigma_h_by_rel_dV": [
                {"rel_dV_from": lo, "rel_dV_to": hi,
                 **distribution([r["delta_sigma_h_eV_A3"] for r in sel if lo <= abs(r["rel_dV"]) < hi],
                                stress_unit=True)}
                for lo, hi in zip(REL_DV_BINS[:-1], REL_DV_BINS[1:])],
        }
    paired_focus = {r["frame_1"] for r in groups["focus"]} | {r["frame_2"] for r in groups["focus"]}
    report = {
        "frames": len(frames), "stress_labelled": len(sym),
        "focus": {"natoms": focus_natoms, "top": focus_top, "frames": sorted(focus),
                  "frames_with_a_pair": len(paired_focus & focus),
                  "label_norm_min_eV_A3": (min(float(np.linalg.norm(frames[k]["stress"])) for k in focus)
                                           if focus else None)},
        "symmetry": {"all": sym_summary(None), "focus": sym_summary(focus),
                     "rule": "flagged when max|s_ij - s_ji| > 2 x half-ulp of the printed stress"},
        "pairing": {"min_rel_dV": min_rel_dv, "max_rel_dV": max_rel_dv, "max_displacement_A": max_disp,
                    "max_pairs_per_frame": max_pairs_per_frame,
                    "rule": "same ordered species, fully periodic, both stress-labelled, "
                            "min_rel_dV <= dV/V1 <= max_rel_dV, every atom within max_displacement_A"},
        "consistency": summary,
        "pairs": rows,
        "units": {"delta_sigma_h": "eV/A^3 (residual / dV)", "residual": "eV", "W_*": "eV"},
    }
    if model_error_rms:
        verdict = {}
        for name in ("focus", "rest"):
            d = summary[name]["delta_sigma_h_eV_A3"]
            ratio = d["rms"] / model_error_rms if d.get("count") else None
            verdict[name] = {"rms_delta_sigma_h_over_model_error": ratio,
                             "same_order_as_model_error": None if ratio is None else ratio >= SAME_ORDER_RATIO}
        report["verdict"] = {"model_error_rms_eV_A3": model_error_rms,
                             "rule": f"same order when rms(delta_sigma_h) / model error >= {SAME_ORDER_RATIO}",
                             **verdict}
    return report


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xyz", nargs="+", required=True, help="labelled extxyz files (all are pooled)")
    ap.add_argument("--focus-natoms", type=int, default=16, help="0 = any size")
    ap.add_argument("--focus-top", type=int, default=40)
    ap.add_argument("--min-rel-dv", type=float, default=1e-4)
    ap.add_argument("--max-rel-dv", type=float, default=0.01)
    ap.add_argument("--max-disp", type=float, default=0.3, help="Å")
    ap.add_argument("--max-pairs-per-frame", type=int, default=3)
    ap.add_argument("--model-error-rms", type=float, default=None, help="eV/Å^3, e.g. diagonal stress rms")
    ap.add_argument("--pairs-out", type=Path, default=None, help="CSV of every pair")
    ap.add_argument("--json-out", type=Path, default=None)
    return ap


def main(argv=None):
    from tools.provenance import run_provenance
    args = build_parser().parse_args(argv)
    frames = load_frames(args.xyz)
    report = probe(frames, args.focus_natoms or None, args.focus_top, args.min_rel_dv, args.max_rel_dv,
                   args.max_disp, args.max_pairs_per_frame, args.model_error_rms)
    report["inputs"] = [str(p) for p in args.xyz]
    report["frame_index"] = [{"file": f["file"], "index": f["index"], "natoms": f["natoms"]} for f in frames]
    report["provenance"] = run_provenance(device=None, argv=argv)
    if args.pairs_out:
        import csv
        args.pairs_out.parent.mkdir(parents=True, exist_ok=True)
        with args.pairs_out.open("w", newline="", encoding="utf-8") as stream:
            if report["pairs"]:
                writer = csv.DictWriter(stream, fieldnames=list(report["pairs"][0]))
                writer.writeheader()
                writer.writerows(report["pairs"])
    text = json.dumps(report, indent=1, default=float)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    brief = {k: report[k] for k in ("frames", "stress_labelled", "focus", "symmetry", "consistency")}
    brief.update(verdict=report.get("verdict"))
    print(json.dumps(brief, indent=1, default=float))
    return report


if __name__ == "__main__":
    main()
