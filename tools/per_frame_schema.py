"""Shared per-frame export schema (stage s24 I1): signed stress components.

One row per (model, split, frame). APUF rows come from
`tools/diagnose_v071.py eval-ckpt --per-frame-out`; MatterSim and CHGNet rows from
`tools/comparator_per_frame.py`. All writers use `signed_stress_columns` and
`frame_identity` from this module, so rows for the same frame id line up across models.

Residual = prediction − label. Stress in eV/Å³ (ASE sign, tensile positive).
Signed columns:
  stress_res_<ij>_eV_A3           all nine entries (row-major xx … zz)
  stress_res_voigt_<c>_eV_A3      six components of the symmetric part (xx yy zz yz xz xy)
  stress_res_hydrostatic_eV_A3    tr(R)/3
  stress_res_dev_<c>_eV_A3        deviatoric part of sym(R): sym(R) − tr(R)/3·I (six components)
  stress_res_dev_norm_eV_A3       Frobenius norm of that deviatoric tensor
  label_stress_hydrostatic_eV_A3  tr(S_label)/3
The magnitude columns (stress_mae_eV_A3, …) are kept unchanged for the existing
consumers (tools/group_bootstrap.py); the signed tensor is no longer lost.

Pure standard library (Python >= 3.9).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

AXES = "xyz"
NINE = tuple(a + b for a in AXES for b in AXES)
VOIGT = (("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("yz", 1, 2), ("xz", 0, 2), ("xy", 0, 1))

SIGNED_STRESS_COLUMNS = (
    tuple(f"stress_res_{c}_eV_A3" for c in NINE)
    + tuple(f"stress_res_voigt_{c}_eV_A3" for c, _, _ in VOIGT)
    + ("stress_res_hydrostatic_eV_A3",)
    + tuple(f"stress_res_dev_{c}_eV_A3" for c, _, _ in VOIGT)
    + ("stress_res_dev_norm_eV_A3", "label_stress_hydrostatic_eV_A3")
)
IDENTITY_COLUMNS = ("model", "frame_id", "group", "volume_A3", "density_atoms_A3")


def signed_stress_columns(residual, label):
    """Signed decomposition of a 3×3 residual (nested lists or array-like). Blank when absent."""
    if residual is None or label is None:
        return {k: "" for k in SIGNED_STRESS_COLUMNS}
    r = [[float(residual[i][j]) for j in range(3)] for i in range(3)]
    out = {f"stress_res_{AXES[i]}{AXES[j]}_eV_A3": r[i][j] for i in range(3) for j in range(3)}
    sym = [[0.5 * (r[i][j] + r[j][i]) for j in range(3)] for i in range(3)]
    p = (r[0][0] + r[1][1] + r[2][2]) / 3.0
    dev = [[sym[i][j] - (p if i == j else 0.0) for j in range(3)] for i in range(3)]
    for name, i, j in VOIGT:
        out[f"stress_res_voigt_{name}_eV_A3"] = sym[i][j]
        out[f"stress_res_dev_{name}_eV_A3"] = dev[i][j]
    out["stress_res_hydrostatic_eV_A3"] = p
    out["stress_res_dev_norm_eV_A3"] = math.sqrt(sum(dev[i][j] ** 2 for i in range(3) for j in range(3)))
    out["label_stress_hydrostatic_eV_A3"] = (float(label[0][0]) + float(label[1][1]) + float(label[2][2])) / 3.0
    return out


def frame_identity(split_dir, split, count, card=None):
    """[(frame_id, group)] for the frames of `split`, in file order.

    frame_id is the dataset index from manifest.json `assignment[split]` (the split
    file is written in that order); group is the card's grouping field named by the
    manifest's `split_field`. Without a manifest both are blank; without --card the
    group is blank. A manifest whose assignment length differs from the file is refused.
    """
    manifest_path = Path(split_dir) / "manifest.json" if split_dir else None
    if manifest_path is None or not manifest_path.exists():
        return [("", "")] * count
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = manifest.get("assignment", {}).get(split)
    if ids is None:
        return [("", "")] * count
    if len(ids) != count:
        raise ValueError(f"manifest assigns {len(ids)} frames to {split}, file has {count}")
    groups = [""] * count
    if card is not None:
        data = json.loads(Path(card).read_text(encoding="utf-8"))
        field = manifest.get("split_field", "group_id_merged")
        table = data["grouping"][field]
        groups = [table[i] for i in ids]
    return list(zip(ids, groups))


def identity_columns(model, frame_id, group, natoms, volume):
    volume = float(volume) if volume is not None else None
    return {"model": model, "frame_id": frame_id, "group": group,
            "volume_A3": "" if volume is None else volume,
            "density_atoms_A3": "" if not volume else natoms / volume}


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
