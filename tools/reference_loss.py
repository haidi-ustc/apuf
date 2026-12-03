"""Framework-free reference training loss in prediction space (stage s24 plan v2 §2, I3).

The objective that the three-model comparison declares, written down algebraically
and independently of any framework. For one optimizer batch of B frames in sampled
order:

    L = λ_E · (1/B) Σ_b (ê_b − e_b)²
      + λ_F · (1/B) Σ_b mean_{3N_b} (F̂_b − F_b)²
      + λ_S · (1/n_S) Σ_{b∈S} mean_9 (Ŝ_b − S_b)²

  ê_b, e_b   predicted / label energy per atom (eV/atom), i.e. total energy / N_b;
  F̂_b, F_b   forces (eV/Å); each frame's squared error is averaged over its own
             3N_b components *before* frames are averaged (no pooling over atoms);
  Ŝ_b, S_b   stress, all nine entries, in GPa (tensile positive, ASE sign);
  S          the first `stress_per_batch` stress-labelled frames in sampled order
             (None = every labelled frame); n_S = max(1, |S|).

This is APUF's training rule (train_apuf.sample_criterion with stress_loss_unit=GPa)
stated without APUF. Frames are plain dicts of Python floats/lists, so the module
has no imports beyond the standard library and runs on any Python >= 3.9:

    {"natoms": N,
     "energy_pred": float, "energy_label": float,          # total energy, eV
     "force_pred": [[fx, fy, fz]] * N, "force_label": ...,   # eV/Å
     "stress_pred": [[...] * 3] * 3 or None,                 # GPa
     "stress_label": [[...] * 3] * 3 or None}                # GPa; None = unlabelled

`gradient` returns the exact derivative of L with respect to the predictions
(dL/d total energy, dL/dF̂ per component, dL/dŜ per entry in 1/GPa).
"""
from __future__ import annotations

import math
import random

GPA_PER_EV_A3 = 160.21766208


def _check(frame):
    n = int(frame["natoms"])
    if n < 1:
        raise ValueError("natoms must be >= 1")
    for key in ("force_pred", "force_label"):
        rows = frame[key]
        if len(rows) != n or any(len(r) != 3 for r in rows):
            raise ValueError(f"{key} must be [natoms][3]")
    for key in ("stress_pred", "stress_label"):
        value = frame.get(key)
        if value is not None and (len(value) != 3 or any(len(r) != 3 for r in value)):
            raise ValueError(f"{key} must be [3][3] or None")
    return n


def stress_set(frames, stress_per_batch=None):
    """Indices (in batch order) of the frames whose stress enters the loss."""
    labelled = [i for i, f in enumerate(frames) if f.get("stress_label") is not None]
    if stress_per_batch is None:
        return labelled
    if stress_per_batch < 0:
        raise ValueError("stress_per_batch must be >= 0")
    return labelled[:stress_per_batch]


def terms(frames, stress_per_batch=None):
    """Unit-weight term values {energy, force, stress} plus the stress set."""
    if not frames:
        raise ValueError("empty batch")
    b = len(frames)
    e = f = 0.0
    for frame in frames:
        n = _check(frame)
        e += (frame["energy_pred"] / n - frame["energy_label"] / n) ** 2
        sq = 0.0
        for p_row, l_row in zip(frame["force_pred"], frame["force_label"]):
            for p, q in zip(p_row, l_row):
                sq += (p - q) ** 2
        f += sq / (3 * n)
    chosen = stress_set(frames, stress_per_batch)
    s = 0.0
    for i in chosen:
        pred, label = frames[i].get("stress_pred"), frames[i]["stress_label"]
        if pred is None:
            raise ValueError(f"frame {i} is in the stress set but has no stress prediction")
        s += sum((pred[r][c] - label[r][c]) ** 2 for r in range(3) for c in range(3)) / 9.0
    return {"energy": e / b, "force": f / b, "stress": s / max(1, len(chosen)),
            "stress_frames": chosen, "n_S": len(chosen), "frames": b}


def loss(frames, lambda_energy=1.0, lambda_force=1.0, lambda_stress=0.1, stress_per_batch=None):
    t = terms(frames, stress_per_batch)
    return lambda_energy * t["energy"] + lambda_force * t["force"] + lambda_stress * t["stress"]


def gradient(frames, lambda_energy=1.0, lambda_force=1.0, lambda_stress=0.1, stress_per_batch=None):
    """dL/d(prediction) per frame: {"energy": float, "force": [[...]], "stress": [[...]] or None}."""
    b = len(frames)
    chosen = set(stress_set(frames, stress_per_batch))
    n_s = max(1, len(chosen))
    out = []
    for i, frame in enumerate(frames):
        n = _check(frame)
        de = lambda_energy * 2.0 * (frame["energy_pred"] / n - frame["energy_label"] / n) / (n * b)
        scale = lambda_force * 2.0 / (3 * n * b)
        df = [[scale * (p - q) for p, q in zip(p_row, l_row)]
              for p_row, l_row in zip(frame["force_pred"], frame["force_label"])]
        ds = None
        if frame.get("stress_pred") is not None:
            if i in chosen:
                pred, label = frame["stress_pred"], frame["stress_label"]
                ds = [[lambda_stress * 2.0 * (pred[r][c] - label[r][c]) / (9.0 * n_s) for c in range(3)]
                      for r in range(3)]
            else:
                ds = [[0.0] * 3 for _ in range(3)]
        out.append({"energy": de, "force": df, "stress": ds})
    return out


# ------------------------------------------------------------------ fixtures

def _frame(rng, natoms, scale, labelled):
    def vec(s):
        return [rng.gauss(0.0, 1.0) * s for _ in range(3)]

    label_f = [vec(0.5) for _ in range(natoms)]
    pred_f = [[x + d for x, d in zip(row, vec(scale))] for row in label_f]
    label_s = [[rng.gauss(0.0, 2.0) for _ in range(3)] for _ in range(3)]
    label_s = [[0.5 * (label_s[r][c] + label_s[c][r]) for c in range(3)] for r in range(3)]
    pred_s = [[label_s[r][c] + rng.gauss(0.0, 1.0) * scale for c in range(3)] for r in range(3)]
    energy = -1.9 * natoms + rng.gauss(0.0, 0.1)
    return {"natoms": natoms, "energy_label": energy,
            "energy_pred": energy + rng.gauss(0.0, 1.0) * scale * natoms,
            "force_label": label_f, "force_pred": pred_f,
            "stress_label": label_s if labelled else None, "stress_pred": pred_s}


def conformance_batches(seed=0):
    """Deliberately unequal batches: N ∈ {2, 8, 32}, residual scales 1e-4 … 1e1,
    zero / one / all stress labels, and a partial final batch.

    Returns [(name, frames, stress_per_batch)]. Every frame carries a stress
    prediction; unlabelled frames have stress_label None.
    """
    rng = random.Random(seed)
    sizes = [2, 8, 32, 8, 2, 32, 8, 2]
    scales = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 3e-3, 3e0]

    def batch(pattern, count=8):
        return [_frame(rng, sizes[k % 8], scales[k % 8], pattern(k)) for k in range(count)]

    return [
        ("all_stress_unequal_N", batch(lambda k: True), None),
        ("one_stress_label", batch(lambda k: k == 5), None),
        ("zero_stress_labels", batch(lambda k: False), None),
        ("stress_per_batch_2_of_8", batch(lambda k: True), 2),
        ("partial_final_batch_3", batch(lambda k: True, count=3), None),
        ("equal_N_all_stress", [_frame(rng, 8, s, True) for s in scales], None),
    ]


def max_deviation(a, b):
    """(max absolute, max relative) deviation between two nested float structures."""
    flat_a, flat_b = list(_flatten(a)), list(_flatten(b))
    if len(flat_a) != len(flat_b):
        raise ValueError(f"shape mismatch {len(flat_a)} vs {len(flat_b)}")
    worst_abs = worst_rel = 0.0
    for x, y in zip(flat_a, flat_b):
        if math.isnan(x) or math.isnan(y):
            return float("nan"), float("nan")
        d = abs(x - y)
        worst_abs = max(worst_abs, d)
        worst_rel = max(worst_rel, d / max(abs(y), 1e-300) if d else 0.0)
    return worst_abs, worst_rel


def _flatten(x):
    if x is None:
        return
    if isinstance(x, (list, tuple)):
        for v in x:
            yield from _flatten(v)
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from _flatten(x[k])
    else:
        yield float(x)
