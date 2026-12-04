"""Stress error decomposition for every evaluation (stage s24 V2).

The s24 stress audit was a hand-written script; this module states the same three numbers
for any set of frames, and is called by `train_apuf.evaluate(..., stress_components=True)`
(`train_apuf.py --stress-components`, test metrics) and by
`tools/diagnose_v071.py eval-ckpt --stress-components` (every evaluated split and graph config).

Input per frame: the 3×3 residual R = prediction − label (eV/Å³, ASE sign; all nine entries),
optionally the label S, cell volume V and atom count N. Definitions (n frames):

  diagonal / off-diagonal
    rms_diagonal      sqrt( Σ_frames Σ_i R_ii² / (3n) )
    rms_offdiagonal   sqrt( Σ_frames Σ_{i≠j} R_ij² / (6n) )
    rms_all           sqrt( Σ_frames Σ_ij R_ij² / (9n) )
    squared_share.diagonal / .offdiagonal   their shares of Σ‖R‖²_F

  hydrostatic / deviatoric (exact split of the squared Frobenius norm)
    p = tr(R)/3,  sym = (R + Rᵀ)/2,  dev = sym − p·I,  skew = (R − Rᵀ)/2
    ‖R‖² = 3p² + ‖dev‖² + ‖skew‖²
    squared_share.hydrostatic = Σ 3p² / Σ ‖R‖²   (likewise deviatoric, antisymmetric)

  concentration
    frames ranked by ‖R‖²_F (descending); top q: k = max(1, ceil(q·n)) frames
    top_share[q] = Σ_top-k ‖R‖² / Σ ‖R‖²,  q ∈ {0.01, 0.05}; k is reported

  correlations (Pearson, per-frame rms = ‖R‖_F/3)
    with ‖S‖_F (label stress magnitude) and with N/V (number density) when given.

Pure standard library (Python >= 3.9).
"""
from __future__ import annotations

import math

GPA_PER_EV_A3 = 160.21766208
QUANTILES = (0.01, 0.05)


def frame_terms(r):
    """Per-frame squared-error pieces of a 3×3 residual (nested lists)."""
    r = [[float(r[i][j]) for j in range(3)] for i in range(3)]
    total = sum(r[i][j] ** 2 for i in range(3) for j in range(3))
    diag = sum(r[i][i] ** 2 for i in range(3))
    p = (r[0][0] + r[1][1] + r[2][2]) / 3.0
    sym = [[0.5 * (r[i][j] + r[j][i]) for j in range(3)] for i in range(3)]
    dev = sum((sym[i][j] - (p if i == j else 0.0)) ** 2 for i in range(3) for j in range(3))
    skew = sum((0.5 * (r[i][j] - r[j][i])) ** 2 for i in range(3) for j in range(3))
    return {"total": total, "diagonal": diag, "offdiagonal": total - diag,
            "hydrostatic": 3.0 * p * p, "deviatoric": dev, "antisymmetric": skew, "pressure_residual": p}


def pearson(x, y):
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0.0 or syy == 0.0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def stress_component_report(residuals, labels=None, volumes=None, natoms=None):
    """The decomposition above for frames with a stress label. Returns None for no frames."""
    n = len(residuals)
    if n == 0:
        return None
    terms = [frame_terms(r) for r in residuals]
    total = sum(t["total"] for t in terms)

    def share(key):
        return sum(t[key] for t in terms) / total if total > 0 else None

    ranked = sorted(range(n), key=lambda k: terms[k]["total"], reverse=True)
    concentration = {}
    for q in QUANTILES:
        k = max(1, math.ceil(q * n))
        top = sum(terms[i]["total"] for i in ranked[:k])
        concentration[f"top_{q * 100:g}pct"] = {"frames": k, "share": top / total if total > 0 else None}
    rms = {"all": math.sqrt(total / (9 * n)),
           "diagonal": math.sqrt(sum(t["diagonal"] for t in terms) / (3 * n)),
           "offdiagonal": math.sqrt(sum(t["offdiagonal"] for t in terms) / (6 * n))}
    frame_rms = [math.sqrt(t["total"] / 9.0) for t in terms]
    out = {
        "frames": n,
        "rms_eV_A3": rms,
        "rms_GPa": {k: v * GPA_PER_EV_A3 for k, v in rms.items()},
        "diagonal_over_offdiagonal_rms": rms["diagonal"] / rms["offdiagonal"] if rms["offdiagonal"] > 0 else None,
        "squared_share": {"hydrostatic": share("hydrostatic"), "deviatoric": share("deviatoric"),
                          "antisymmetric": share("antisymmetric"), "diagonal": share("diagonal"),
                          "offdiagonal": share("offdiagonal")},
        "mean_pressure_residual_eV_A3": sum(t["pressure_residual"] for t in terms) / n,
        "concentration": concentration,
        "top_frames_by_squared_error": ranked[:max(1, math.ceil(QUANTILES[-1] * n))],
        "definitions": "tools/stress_components.py; residual = prediction - label, all nine entries, "
                       "eV/A^3; frame indices are positions among the stress-labelled frames evaluated",
    }
    if labels is not None:
        label_norm = [math.sqrt(sum(float(s[i][j]) ** 2 for i in range(3) for j in range(3))) for s in labels]
        out["corr_frame_rms_vs_label_norm"] = pearson(frame_rms, label_norm)
    if volumes is not None and natoms is not None:
        density = [a / v if v > 0 else 0.0 for a, v in zip(natoms, volumes)]
        out["corr_frame_rms_vs_number_density"] = pearson(frame_rms, density)
    return out
