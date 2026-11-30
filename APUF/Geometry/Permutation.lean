import APUF.Foundation.Config

/-!
# Finite-sum permutation invariance

Atomic total energy is a finite sum of per-atom contributions. Reindexing the
atoms cannot change that sum.
-/

universe u

namespace APUF.Geometry

theorem finiteSum_permutation_invariant
    {Atom : Type u} [Fintype Atom]
    (f : Atom → ℝ) (σ : Equiv.Perm Atom) :
    (∑ i, f (σ i)) = ∑ i, f i := by
  exact Equiv.sum_comp σ f

end APUF.Geometry
