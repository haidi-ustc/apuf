import APUF.Geometry.AngularInvariant

/-!
# Quadrupole Gram invariants

A traceless second angular moment is a symmetric rank-2 tensor.  Under an
orthogonal coordinate change it transforms by an inner-product-preserving
representation (the Frobenius product on tensors).  This module formalizes
the final invariant contraction: any such representation preserves the
Gram entries.  The concrete PyTorch construction and its trace subtraction
are checked numerically by the sparse/dense and rotation tests.
-/

namespace APUF.Geometry.QuadrupoleInvariant

def quadrupoleGramEntry {Q : Type*} (frobenius : Q → Q → ℝ)
    (moments : Fin n → Q) (a b : Fin n) : ℝ :=
  APUF.Geometry.AngularInvariant.gramEntry frobenius moments a b

def transformQuadrupoles {Q : Type*}
    (T : Q → Q) (moments : Fin n → Q) : Fin n → Q :=
  fun k => T (moments k)

theorem quadrupoleGram_invariant
    {Q : Type*}
    (frobenius : Q → Q → ℝ)
    (T : Q → Q)
    (moments : Fin n → Q)
    (hT : ∀ x y, frobenius (T x) (T y) = frobenius x y)
    (a b : Fin n) :
    quadrupoleGramEntry frobenius (transformQuadrupoles T moments) a b =
      quadrupoleGramEntry frobenius moments a b := by
  simp [quadrupoleGramEntry, transformQuadrupoles,
    APUF.Geometry.AngularInvariant.gramEntry, hT]

end APUF.Geometry.QuadrupoleInvariant
