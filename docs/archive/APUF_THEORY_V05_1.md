# APUF Theory V0.5.1 — correction notes

## Lean module dependency

`SpectralTail.lean` uses `lecer_readout_error_bound`, declared in
`APUF.Representation.Approximation`. It now explicitly imports
`APUF.Representation.ApproximationBounds`. Each module is compiled separately
by OneKey; root import order does not make declarations available to a
separately compiled source module.

## Index convention

The spectral tail uses zero-based singular-value indices:
`sum_{k in [r,q)} sigma_k^2`.
This matches the Python/NumPy slice `singular_values[rank:]`.

## Removed linter warnings

Unused nonnegativity hypotheses were removed from generic aggregation and
residual-bound theorems. For real numbers, `x^2 <= epsilon^2` and
`0 <= epsilon` imply `x <= epsilon`; no separate `0 <= x` assumption is needed
for that one-sided conclusion.

## Scientific boundary

The residual certificate remains conditional on an equality between a
concrete factorization residual and the spectral tail. The Lean file does not
prove SVD existence, Eckart–Young optimality, or that the trained LECER
parameters attain the truncated-SVD residual.

The energy-readout result in SpectralTail is named `low_rank_energy_error_from_feature_certificate` to make explicit that it assumes a per-feature residual bound; the matrix spectral-tail certificate is not yet connected to each atom's feature error by a formal theorem.
