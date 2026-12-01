import Mathlib

/-!
# LECER approximation-error bounds

This module formalizes a deliberately modest but useful result:

If a scalar atomic readout is L-Lipschitz and the compressed environment
feature differs from the reference feature by at most epsilon per atom,
then the sum of absolute per-atom energy errors is at most N * L * epsilon.

This is a conditional theorem. It does NOT claim that every low-rank
factorization achieves the assumed feature-error bound. That approximation
quality must be established from the learned factors (e.g. via spectral-tail
analysis or measured validation residuals).

The same finite-sum lemma applies to force components and stress components,
but their error assumptions must be bounds on derivatives/Jacobians, not
merely on feature values.
-/

namespace APUF.Representation.Approximation

/-- Generic finite-index aggregation bound. -/
theorem sum_abs_error_le_card_mul
    {I : Type*} [Fintype I] [DecidableEq I]
    (f g : I → ℝ) (delta : ℝ)
    (hpoint : ∀ i, |f i - g i| ≤ delta) :
    (∑ i, |f i - g i|) ≤ (Fintype.card I : ℝ) * delta := by
  classical
  calc
    (∑ i, |f i - g i|) ≤ ∑ _i : I, delta := by
      apply Finset.sum_le_sum
      intro i hi
      exact hpoint i
    _ = (Fintype.card I : ℝ) * delta := by simp

/-- Lipschitz readout transfers a feature approximation bound to
    a per-atom energy approximation bound. -/
theorem lecer_readout_error_bound
    {Atom : Type*} [Fintype Atom] [DecidableEq Atom]
    (feature featureHat : Atom → ℝ)
    (readout : ℝ → ℝ)
    (L epsilon : ℝ)
    (hL : 0 ≤ L)
    (hLipschitz : ∀ x y, |readout x - readout y| ≤ L * |x - y|)
    (hFeature : ∀ i, |featureHat i - feature i| ≤ epsilon) :
    (∑ i, |readout (featureHat i) - readout (feature i)|)
      ≤ (Fintype.card Atom : ℝ) * (L * epsilon) := by
  apply sum_abs_error_le_card_mul
  · intro i
    exact le_trans (hLipschitz (featureHat i) (feature i))
      (mul_le_mul_of_nonneg_left (hFeature i) hL)

/-- Derivative-observable error bound.

Forces and stress are covered by instantiating I with Cartesian atom
components or strain-tensor components. The hypothesis must bound the
actual derivative error; feature error alone is insufficient.
-/
theorem derivative_observable_error_bound
    {Index : Type*} [Fintype Index] [DecidableEq Index]
    (observable observableHat : Index → ℝ)
    (delta : ℝ)
    (hDerivative : ∀ i, |observableHat i - observable i| ≤ delta) :
    (∑ i, |observableHat i - observable i|)
      ≤ (Fintype.card Index : ℝ) * delta := by
  exact sum_abs_error_le_card_mul observableHat observable delta hDerivative

end APUF.Representation.Approximation
