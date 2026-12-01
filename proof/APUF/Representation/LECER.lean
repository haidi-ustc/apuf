import Mathlib

/-!
# LECER: low-rank environment-conditioned element representation

The correction is scalar-valued. In an equivariant backbone it may only be
added to scalar (0e) channels, not to vector or higher-order irreps.
-/

universe u

namespace APUF.Representation

def lowRankCorrection {Species : Type u}
    (rank width : ℕ)
    (U : Species → Fin width → Fin rank → ℝ)
    (g : Fin rank → ℝ)
    (z : Species) (k : Fin width) : ℝ :=
  ∑ a, U z k a * g a

def lecerScalar {Species : Type u}
    (rank width : ℕ)
    (base : Species → Fin width → ℝ)
    (U : Species → Fin width → Fin rank → ℝ)
    (g : Fin rank → ℝ)
    (alpha : ℝ)
    (z : Species) (k : Fin width) : ℝ :=
  base z k + alpha * lowRankCorrection rank width U g z k

theorem zeroGate_recovers_base
    {Species : Type u}
    (rank width : ℕ)
    (base : Species → Fin width → ℝ)
    (U : Species → Fin width → Fin rank → ℝ)
    (g : Fin rank → ℝ)
    (z : Species) (k : Fin width) :
    lecerScalar rank width base U g 0 z k = base z k := by
  simp [lecerScalar]

/-- Parameter count of a per-species low-rank projection table. -/
def lowRankParameterCount (speciesCount width rank : ℕ) : ℕ :=
  speciesCount * width * rank

/-- Parameter count of a full-width square environment projection table. -/
def fullRankParameterCount (speciesCount width : ℕ) : ℕ :=
  speciesCount * width * width

theorem lowRank_parameter_count_le_full
    (speciesCount width rank : ℕ)
    (hr : rank ≤ width) :
    lowRankParameterCount speciesCount width rank ≤
      fullRankParameterCount speciesCount width := by
  unfold lowRankParameterCount fullRankParameterCount
  exact Nat.mul_le_mul_left (speciesCount * width) hr

end APUF.Representation
