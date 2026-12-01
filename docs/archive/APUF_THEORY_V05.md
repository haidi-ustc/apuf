# APUF Theory V0.5 — spectral-tail and effective-rank research

## 1. Why this stage

V0.4.8 established conditional propagation from feature error to atomic
energy-readout error. V0.5 studies how low-rank truncation produces a feature
error certificate and how to choose rank under an accuracy tolerance.

## 2. Spectral-tail relation

For a matrix U with singular values sigma_1 >= ... >= sigma_q >= 0,
the truncated-SVD residual satisfies the classical identity:

||U - U_r||_F^2 = sum_{k=r}^{q-1} sigma_k^2 (zero-based indexing).

This is the Eckart–Young truncated-SVD result. The V0.5 Lean module defines
the squared spectral tail and proves nonnegativity plus the conditional
residual certificate: if a concrete residual squared equals the tail and
the tail is <= epsilon^2, then residual <= epsilon.

Important boundary: the Lean module does NOT prove the SVD identity or
Eckart–Young optimality. The Python test checks the identity numerically for
finite matrices. A full Lean proof of matrix spectral decomposition and
optimality is a separate, much larger formalization task.

## 3. Energy propagation

If each scalar feature residual is <= epsilon and the atomic readout is
L-Lipschitz, V0.4.8 gives total absolute atomic energy error <= N L epsilon.
V0.5 keeps the feature-error certificate and spectral residual certificate
as separate conditional results. An additional matrix-to-feature lemma is
still required to derive the per-feature bound from a concrete spectral tail.

## 4. Force and stress

Feature error alone is insufficient. For force, require a bound on the
coordinate derivative/Jacobian residual. For stress, require a bound on
the strain derivative residual. The derivative-observable Lean theorem
aggregates componentwise bounds; it does not derive them from spectral tail.

## 5. Effective-rank selection

The Python utility selects the smallest rank r satisfying:

||sigma[r:]||_2 / ||sigma||_2 <= tolerance.

It reports:
- full matrix parameters m*n;
- factor parameters r*(m+n);
- Frobenius residual;
- spectral-tail prediction;
- relative residual.

This is a matrix diagnostic. It is not yet an adaptive per-atom rank mechanism
inside the neural potential. Integration is gated on accuracy and runtime
experiments.

## 6. Complexity caveat

Factor parameter count is lower only when r(m+n) < mn. SVD setup itself costs
computation; it is an offline diagnostic, not an inference-time operation.
Runtime speedup must be measured in the actual model with matched data,
hardware, batch sizes and derivative training.

## 7. Acceptance experiments

1. Compare exact SVD residual and spectral tail.
2. Sweep rank and record residual / parameter count.
3. Fit low-rank factors and compare against truncated-SVD oracle.
4. Evaluate energy, force and stress errors on DFT validation/test sets.
5. Benchmark baseline, LECER low-rank, and full-width branch on the same GPU.


## V0.5.1 proof hygiene

- `SpectralTail` explicitly imports `ApproximationBounds`; Lean modules are
  compiled independently by OneKey, so relying on the root import order is
  invalid.
- Spectral-tail indices are zero-based and use the half-open interval `[r,q)`,
  matching NumPy/Python `singular_values[rank:]`.
- Removed unused nonnegativity hypotheses from generic absolute-error
  aggregation and residual-bound statements. The residual bound follows from
  `residual^2 <= epsilon^2` and `epsilon >= 0`; it does not require residual
  nonnegativity to conclude `residual <= epsilon`.
