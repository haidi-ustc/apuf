"""Label-side stress convention check (pure Python, no torch/ASE/numpy).

APUF computes stress as sigma = (1/V) dE/d eps (tensile positive, eV/A^3),
so for any structure tr(sigma)/3 = dE/dV. This module checks whether a
dataset's stored ``stress=`` labels obey the same relation by fitting
E(V) across frames of one composition and regressing tr(sigma)/3 against
the fitted dE/dV.

Interpretation of the regression slope ``k`` in ``tr(sigma)/3 ~ k dE/dV``:
  k ~ +1        labels match the APUF/ASE convention in eV/A^3;
  k ~ -1        labels use the compressive-positive (pressure/VASP) sign;
  |k| ~ 160     labels are in GPa; |k| ~ 1602 labels are in kBar;
  |k| ~ V       labels are a virial (energy units), not a stress.
The fit is only meaningful if the frames span a range of volumes; thermal
noise in E and sigma lowers the correlation but should not flip the sign.

Usage: python -m src.stress_convention path/to/data.extxyz

Requires Python >= 3.9 (the project's supported interpreter); do not use
3.10+ stdlib such as statistics.correlation here.
"""
from __future__ import annotations
import math, sys
from collections import defaultdict
from .data_pipeline import parse_extxyz


def _det3(m):
    a, b, c = m[0:3], m[3:6], m[6:9]
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def _pearson(x, y):
    """Pearson correlation (statistics.correlation needs Python 3.10+).

    Returns nan when either input has zero variance.
    """
    n = len(x)
    mx = sum(x)/n; my = sum(y)/n
    sxy = sum((a - mx)*(b - my) for a, b in zip(x, y))
    sxx = sum((a - mx)**2 for a in x)
    syy = sum((b - my)**2 for b in y)
    if sxx <= 0.0 or syy <= 0.0:
        return float("nan")
    return sxy/math.sqrt(sxx*syy)


def _solve(a, b):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(b)
    a = [row[:] for row in a]; b = b[:]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(a[r][k]))
        a[k], a[p] = a[p], a[k]; b[k], b[p] = b[p], b[k]
        if abs(a[k][k]) < 1e-300:
            raise ValueError("singular fit; volumes do not vary enough")
        for r in range(k+1, n):
            f = a[r][k]/a[k][k]
            for c in range(k, n):
                a[r][c] -= f*a[k][c]
            b[r] -= f*b[k]
    x = [0.0]*n
    for k in reversed(range(n)):
        x[k] = (b[k] - sum(a[k][j]*x[j] for j in range(k+1, n)))/a[k][k]
    return x


def stress_volume_consistency(frames, min_frames=8):
    """Return slope/correlation of tr(sigma)/3 against fitted dE/dV.

    ``frames`` are dicts from ``parse_extxyz``. Only frames with energy,
    stress and lattice are used, restricted to the most common composition.
    """
    groups = defaultdict(list)
    for fr in frames:
        if fr.get("energy") is None or fr.get("stress") is None or fr.get("lattice") is None:
            continue
        groups[tuple(sorted(fr["composition"].items()))].append(fr)
    if not groups:
        raise ValueError("no frames carry energy, stress and lattice together")
    comp, used = max(groups.items(), key=lambda kv: len(kv[1]))
    if len(used) < min_frames:
        raise ValueError(f"need >= {min_frames} labelled frames of one composition, got {len(used)}")
    vol = [abs(_det3(fr["lattice"])) for fr in used]
    energy = [fr["energy"] for fr in used]
    trace = [(fr["stress"][0] + fr["stress"][4] + fr["stress"][8])/3.0 for fr in used]
    mean_v = sum(vol)/len(vol)
    scale = max(abs(v - mean_v) for v in vol)
    if scale <= 1e-9*mean_v:
        raise ValueError("all frames have the same volume; dE/dV cannot be fitted")
    x = [(v - mean_v)/scale for v in vol]
    # Quadratic E(V) by least squares in a centred/scaled variable.
    s = [sum(t**k for t in x) for k in range(5)]
    rhs = [sum(t**k*e for t, e in zip(x, energy)) for k in range(3)]
    _, c1, c2 = _solve([[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]], rhs)
    dedv = [(c1 + 2.0*c2*t)/scale for t in x]
    slope = sum(d*p for d, p in zip(dedv, trace))/sum(d*d for d in dedv)
    corr = _pearson(dedv, trace)
    if not math.isfinite(slope):
        raise ValueError("non-finite slope")
    return {
        "composition": dict(comp), "frames_used": len(used),
        "volume_min_A3": min(vol), "volume_max_A3": max(vol),
        "slope_trace_over_dEdV": slope, "correlation": corr,
        "volume_trace_correlation": _pearson(vol, trace),
    }


def classify(slope, tol=0.35):
    """Name the convention implied by the regression slope."""
    candidates = {
        "apuf_ase_tensile_positive_eV_A3": 1.0,
        "compressive_positive_eV_A3": -1.0,
        "tensile_positive_GPa": 160.21766208,
        "compressive_positive_GPa": -160.21766208,
        "tensile_positive_kBar": 1602.1766208,
        "compressive_positive_kBar": -1602.1766208,
    }
    for name, ref in candidates.items():
        if abs(slope/ref - 1.0) <= tol:
            return name
    return "unrecognized"


LABEL_GATE_MIN_ABS_CORRELATION=0.9


def label_gate(report, min_abs_correlation=LABEL_GATE_MIN_ABS_CORRELATION):
    """S0 label veto (s10 rev-2 gate, amendment 2).

    STOP only for a *recognized* convention other than the APUF/ASE one with
    |correlation| >= threshold (a clean sign reversal has correlation -1, so
    the absolute value is required). An unrecognized slope, or a weak
    correlation, is INCONCLUSIVE and never stops the stage. PASS needs the
    APUF/ASE convention with |correlation| >= threshold.
    """
    convention = classify(report["slope_trace_over_dEdV"])
    corr = report["correlation"]
    strong = math.isfinite(corr) and abs(corr) >= min_abs_correlation
    if convention == "unrecognized" or not strong:
        return "INCONCLUSIVE"
    if convention == "apuf_ase_tensile_positive_eV_A3":
        return "PASS"
    return "STOP"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m src.stress_convention DATA.extxyz", file=sys.stderr)
        return 2
    report = stress_volume_consistency(parse_extxyz(argv[0]))
    report["convention"] = classify(report["slope_trace_over_dEdV"])
    # The exit code below predates the gate; read label_gate for the S0 decision.
    report["label_gate"] = label_gate(report)
    for key, value in report.items():
        print(f"{key}={value}")
    return 0 if report["convention"] == "apuf_ase_tensile_positive_eV_A3" else 1


if __name__ == "__main__":
    raise SystemExit(main())
