import APUF.Representation.ApproximationBounds

/-!
# Spectral-tail certificates for low-rank environment compression

The module deliberately separates:
1. a spectral-tail quantity computed from singular values;
2. a certificate hypothesis connecting a concrete factorization residual
   to that spectral tail;
3. the resulting residual upper bound.

This file does NOT prove the Eckart–Young theorem or that a learned LECER
factorization attains the spectral-tail optimum. Those require a separate
matrix approximation development. It does prove that, once the residual
certificate and tail threshold are supplied, the resulting error bound follows.
-/

namespace APUF.Representation.SpectralTail

/-- Squared spectral tail after retaining the first `r` singular values,
    using zero-based singular-value indices in the half-open range `[r, q)`. -/
def spectralTailEnergy (sigma : ℕ → ℝ) (r q : ℕ) : ℝ :=
  ∑ k ∈ Finset.Ico r q, (sigma k) ^ 2

theorem spectralTailEnergy_nonneg
    (sigma : ℕ → ℝ) (r q : ℕ) :
    0 ≤ spectralTailEnergy sigma r q := by
  unfold spectralTailEnergy
  apply Finset.sum_nonneg
  intro k hk
  exact sq_nonneg (sigma k)

/-- If the squared Frobenius residual is certified by the spectral tail,
    and the tail is below epsilon squared, the residual is at most epsilon. -/
theorem residual_bound_from_spectral_tail
    (residual tail epsilon : ℝ)
    (heps_nonneg : 0 ≤ epsilon)
    (hcertificate : residual ^ 2 = tail)
    (htail : tail ≤ epsilon ^ 2) :
    residual ≤ epsilon := by
  nlinarith

/-- Conditional low-rank energy error bound:
    a certified feature residual `epsilon`, together with an L-Lipschitz
    atomic readout, bounds the total absolute atomic energy error. -/
theorem low_rank_energy_error_from_feature_certificate
    {Atom : Type*} [Fintype Atom] [DecidableEq Atom]
    (feature featureHat : Atom → ℝ)
    (readout : ℝ → ℝ)
    (L epsilon : ℝ)
    (hL : 0 ≤ L)
    (hLip : ∀ x y, |readout x - readout y| ≤ L * |x - y|)
    (hFeature : ∀ i, |featureHat i - feature i| ≤ epsilon) :
    (∑ i, |readout (featureHat i) - readout (feature i)|)
      ≤ (Fintype.card Atom : ℝ) * L * epsilon := by
  calc
    (∑ i, |readout (featureHat i) - readout (feature i)|)
      ≤ (Fintype.card Atom : ℝ) * (L * epsilon) := by
        apply APUF.Representation.Approximation.lecer_readout_error_bound
          feature featureHat readout L epsilon hL hLip hFeature
    _ = (Fintype.card Atom : ℝ) * L * epsilon := by ring

end APUF.Representation.SpectralTail
