# LECER V0.4.8 — approximation-error propagation

## Research question

A low-rank parameter count reduction is not enough. We need a conditional
error statement connecting compressed environment features to energy errors,
and separate derivative-level conditions for force and stress.

## Energy bound

Let `s_i` be the reference scalar environment feature and `sHat_i` its
low-rank approximation. Assume:

1. Per-atom feature residual: `|sHat_i - s_i| <= epsilon`.
2. Atomic energy readout is L-Lipschitz:
   `|rho(x)-rho(y)| <= L |x-y|`.
3. Total energy is the sum of atomic readouts.

Then:

`|rho(sHat_i)-rho(s_i)| <= L epsilon`.

Summing absolute per-atom errors gives:

`sum_i |rho(sHat_i)-rho(s_i)| <= N L epsilon`.

The Lean theorem proves this finite-sum error bound. It is a conditional
guarantee: it does not prove that a learned rank-r factorization satisfies
the feature residual assumption.

For vector-valued environments, replace absolute value with a norm and use
a norm-Lipschitz readout. The current Lean theorem deliberately starts with
the scalar channel used by LECER's invariant branch.

## Force and stress: crucial distinction

Feature-value error alone does not imply a force-error bound. Forces depend on
coordinate derivatives. A valid force bound needs a derivative/Jacobian
residual assumption, for example:

`|d EHat / d r_(i,a) - d E / d r_(i,a)| <= delta_F`.

Then the same finite-sum theorem bounds the L1 sum of Cartesian force-component
errors by `3 N delta_F`.

Likewise, stress needs a strain-derivative residual assumption:

`|d EHat / d eps_(a,b) - d E / d eps_(a,b)| <= delta_eps`.

After volume normalization, the stress-component error bound also depends on
the reference volume and any volume mismatch convention.

The Lean module formalizes a generic derivative-observable aggregation bound.
It does not infer derivative error from feature error.

## What remains to prove or measure

1. A rank-r approximation theorem for the chosen LECER factorization, such as
   a spectral-tail bound for a specified matrix approximation.
2. A computable bound for feature residuals on actual chemical environments.
3. Derivative/Jacobian residual bounds for force and strain response.
4. Validation against DFT energy, force and stress labels.
5. Matched baseline vs low-rank vs full-width runtime and accuracy ablations.

## Practical model implication

The readout Lipschitz constant can be controlled or estimated through
spectral normalization / operator-norm constraints, but these constraints
must be checked against training stability and accuracy. Do not impose them
without ablation.
