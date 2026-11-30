import Mathlib

/-!
# Angular Gram invariants

The APUF-Invariant angular branch forms weighted direction moments and feeds
their pairwise inner products (a Gram matrix) to a scalar readout.
Any orthogonal transformation preserves these Gram entries. This generic
lemma captures the mathematical property used by the implementation.
-/

namespace APUF.Geometry.AngularInvariant

def gramEntry {V : Type*} (inner : V → V → ℝ)
    (moments : Fin n → V) (a b : Fin n) : ℝ :=
  inner (moments a) (moments b)

def transformMoments {V : Type*}
    (T : V → V) (moments : Fin n → V) : Fin n → V :=
  fun k => T (moments k)

theorem gramEntry_invariant
    {V : Type*}
    (inner : V → V → ℝ)
    (T : V → V)
    (moments : Fin n → V)
    (hT : ∀ x y, inner (T x) (T y) = inner x y)
    (a b : Fin n) :
    gramEntry inner (transformMoments T moments) a b =
      gramEntry inner moments a b := by
  simp [gramEntry, transformMoments, hT]

end APUF.Geometry.AngularInvariant
