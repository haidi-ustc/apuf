"""Explicit per-element volume basis in the energy (stage s24 V1, `--volume-basis`).

Exact functional form. For a frame periodic in all three directions, with N atoms, cell volume
V (Å^3) and volume per atom v = V/N (Å^3/atom):

    E_vol = Σ_i φ_{Z_i}(v) = Σ_e n_e φ_e(v),      φ_e(v) = Σ_{m ∈ basis} w_{e,m} · m(v)   [eV]

  w_{e,m}   learned, one per element and selected monomial, in eV, zero at initialisation;
  v0        fixed reference volume per atom (Å^3/atom), a model constant stored in the checkpoint
            config: by default the mean V/N of the fully periodic training frames, or
            --volume-basis-v0. It makes every monomial dimensionless, so every w carries eV.

Monomials (dimensionless), their v-derivative and the pressure one unit of w produces.
P = −tr(σ)/3 = −dE/dV, and for E = Σ_e n_e φ_e(v), dE/dV = (1/N) Σ_e n_e φ_e'(v):

    name   m(v)          m'(v)          pressure per unit w (eV/Å^3)
    v      v/v0          1/v0           −1/v0                 (constant)
    v2     (v/v0)^2      2v/v0^2        −2v/v0^2              (∝ v)
    inv    v0/v          −v0/v^2        +v0/v^2               (∝ 1/v^2)
    ln     ln(v/v0)      1/v            −1/v                  (∝ 1/v)

No constant monomial: a per-element constant duplicates the atomic energy (s24 V1 correction).

Presets (or a comma list of monomials, e.g. `v,ln`). For one element with weights w_m:

    off             none — the v0.7.2 model, bit for bit (no parameter is registered)
    audit           v, v2, ln   P(v) = γ + α·v − β/v  with  γ = −w_v/v0,  α = −2·w_v2/v0^2,  β = w_ln
                    — the {const, v, 1/v} pressure family the s24 stress audit selected
                    (validation fit, −20.9 % test stress rms)
    linear          v           P = −w_v/v0                          (constant pressure)
    inverse         inv         P = w_inv·v0/v^2
    linear_inverse  v, inv      P = −w_v/v0 + w_inv·v0/v^2           (const + 1/v^2: the family
                                the first V1 draft fitted by mistake; kept so the choice is auditable)

With several elements, replace each w by its composition average Σ_e n_e w_{e,m} / N.

Consequences: forces are unchanged (V does not depend on atomic positions); the stress added
is dE/dV · I (ASE sign, σ = (1/V)∂E/∂ε, ∂V/∂ε_ij = V δ_ij at ε = 0), so only the hydrostatic
part moves; frames not periodic in all three directions get E_vol = 0. Non-positive volume per
atom is an error (1/v and ln v are undefined there), never a NaN.

The name `cubic` (draft: a·v/v0 + b·v0/v + c) is withdrawn and refused, because it did not
reproduce the audit's pressure family. Pure standard library (Python >= 3.9).
"""
from __future__ import annotations

import math

MONOMIALS = ("v", "v2", "inv", "ln")
PRESETS = {"off": (), "audit": ("v", "v2", "ln"), "linear": ("v",), "inverse": ("inv",),
           "linear_inverse": ("v", "inv")}
WITHDRAWN = {"cubic": "withdrawn in s24 V1: phi = a*v/v0 + b*v0/v + c gives P = const + 1/v^2, not the audit "
                      "family; use --volume-basis audit (v, v2, ln) or linear_inverse (v, inv)"}
PRESSURE = {"v": "-1/v0", "v2": "-2*v/v0^2", "inv": "+v0/v^2", "ln": "-1/v"}
FORM = ("phi_e(v) = sum_m w_em * m(v) [eV], v = V/N [A^3/atom], m in {v: v/v0, v2: (v/v0)^2, inv: v0/v, "
        "ln: ln(v/v0)}, fully periodic frames only; stress = dE/dV * I, P = -dE/dV")


def resolve(spec):
    """Monomials of a preset name or comma list, in canonical MONOMIALS order."""
    spec = str(spec).strip()
    if spec in WITHDRAWN:
        raise ValueError(f"volume basis {spec!r} is {WITHDRAWN[spec]}")
    if spec in PRESETS:
        return PRESETS[spec]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [s for s in names if s not in MONOMIALS]
    if not names or unknown:
        raise ValueError(f"volume basis must be one of {tuple(PRESETS)} or a comma list of {MONOMIALS}, "
                         f"got {spec!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"repeated monomial in volume basis {spec!r}")
    return tuple(m for m in MONOMIALS if m in names)


def normalize(spec):
    """Canonical spelling: the preset name when the monomials equal a preset, else 'm1,m2'."""
    terms = resolve(spec)
    for name, preset in PRESETS.items():
        if preset == terms:
            return name
    return ",".join(terms)


def check(spec, v0):
    """Validated (canonical spec, v0): v0 is None for off and a positive finite float otherwise."""
    spec = normalize(spec)
    if spec == "off":
        return spec, None
    if v0 is None:
        raise ValueError("a volume basis needs the reference volume per atom v0 (A^3/atom)")
    v0 = float(v0)
    if not (math.isfinite(v0) and v0 > 0.0):
        raise ValueError(f"v0 must be a positive finite volume per atom, got {v0!r}")
    return spec, v0


def config_entries(config):
    """(spec, v0) recorded in a checkpoint config; configs written before s24 V1 load as 'off'."""
    return check(config.get("volume_basis", "off"), config.get("volume_basis_v0"))


def _positive(v):
    if not (v > 0.0):
        raise ValueError(f"volume per atom must be positive, got {v!r}")


def monomials(spec, v, v0):
    """{monomial: m(v)} for the basis."""
    _positive(v)
    x = v / v0
    values = {"v": x, "v2": x * x, "inv": 1.0 / x, "ln": math.log(x)}
    return {m: values[m] for m in resolve(spec)}


def monomial_derivatives(spec, v, v0):
    """{monomial: dm/dv} (1/Å^3)."""
    _positive(v)
    values = {"v": 1.0 / v0, "v2": 2.0 * v / (v0 * v0), "inv": -v0 / (v * v), "ln": 1.0 / v}
    return {m: values[m] for m in resolve(spec)}


def energy(spec, weights, counts, volume, v0):
    """E_vol in eV. weights: {element: {monomial: eV}}; counts: {element: n_e}; volume: V (Å^3)."""
    if not resolve(spec):
        return 0.0
    n = sum(counts.values())
    m = monomials(spec, volume / n, v0)
    return sum(n_e * sum(weights[e].get(k, 0.0) * m[k] for k in m) for e, n_e in counts.items())


def denergy_dvolume(spec, weights, counts, volume, v0):
    """dE_vol/dV in eV/Å^3 (analytic) = (1/N) Σ_e n_e φ_e'(v); the hydrostatic stress the basis adds."""
    if not resolve(spec):
        return 0.0
    n = sum(counts.values())
    d = monomial_derivatives(spec, volume / n, v0)
    return sum(n_e * sum(weights[e].get(k, 0.0) * d[k] for k in d) for e, n_e in counts.items()) / n


def pressure(spec, weights, counts, volume, v0):
    """P = −dE_vol/dV (eV/Å^3, compression positive)."""
    return -denergy_dvolume(spec, weights, counts, volume, v0)


def stress_contribution(spec, weights, counts, volume, v0):
    """3×3 stress (eV/Å^3, ASE sign) the basis adds: dE_vol/dV on the diagonal, zero elsewhere."""
    p = denergy_dvolume(spec, weights, counts, volume, v0)
    return [[p if i == j else 0.0 for j in range(3)] for i in range(3)]


def audit_pressure_coefficients(w_v, w_v2, w_ln, v0):
    """(γ, α, β) of P(v) = γ + α·v − β/v produced by the audit preset with weights w (eV)."""
    return -w_v / v0, -2.0 * w_v2 / (v0 * v0), w_ln


def describe(spec):
    """Per-monomial pressure law of a basis, for logs and provenance."""
    return {m: PRESSURE[m] for m in resolve(spec)}


def reference_volume_per_atom(frames):
    """Mean V/N over frames periodic in all three directions. frames: iterable of
    (volume_A3, natoms, pbc_tuple). Raises if there is none (the basis would be inert)."""
    values = [volume / natoms for volume, natoms, pbc in frames if all(pbc) and natoms > 0]
    if not values:
        raise ValueError("no fully periodic training frame: cannot set the volume-basis v0")
    return sum(values) / len(values)


def nonpositive_volume_frames(frames):
    """Indices of fully periodic frames with V/N <= 0 (or non-finite); frames as above."""
    return [k for k, (volume, natoms, pbc) in enumerate(frames)
            if all(pbc) and not (natoms > 0 and math.isfinite(volume) and volume / natoms > 0.0)]


def active_parameters(spec, elements):
    """Parameters the basis adds that can receive a gradient: one per monomial per present element."""
    return len(resolve(spec)) * len(set(elements))
