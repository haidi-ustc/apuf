import APUF.Representation.ApproximationBounds

/-!
# Concrete force and stress error budgets

These theorems specialize the generic derivative-observable aggregation bound
to 3 Cartesian components per atom and 9 components of a 3x3 stress tensor.
They are conditional componentwise bounds; they do not derive derivative
accuracy from energy or feature accuracy.
-/

namespace APUF.Physics.ObservableBounds

/-- Sum of absolute Cartesian force-component errors for N atoms. -/
theorem force_l1_error_bound
    (N : ℕ)
    (force forceHat : Fin (3 * N) → ℝ)
    (deltaF : ℝ)
    (hForce : ∀ k, |forceHat k - force k| ≤ deltaF) :
    (∑ k, |forceHat k - force k|) ≤ (3 * N : ℝ) * deltaF := by
  simpa using
    (APUF.Representation.Approximation.derivative_observable_error_bound
      force forceHat deltaF hForce)

/-- Sum of absolute 3x3 stress-component errors. -/
theorem stress_l1_error_bound
    (stress stressHat : Fin 9 → ℝ)
    (deltaStress : ℝ)
    (hStress : ∀ k, |stressHat k - stress k| ≤ deltaStress) :
    (∑ k, |stressHat k - stress k|) ≤ (9 : ℝ) * deltaStress := by
  simpa using
    (APUF.Representation.Approximation.derivative_observable_error_bound
      stress stressHat deltaStress hStress)

end APUF.Physics.ObservableBounds
