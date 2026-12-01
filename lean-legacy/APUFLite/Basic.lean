import Mathlib

/-!
# APUF-Lite: algebraic core

These proofs formalize structural properties of a gated per-atom energy model.
They do not prove approximation accuracy or the geometric invariance of a
particular neural descriptor.
-/

namespace APUFLite

variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Per-atom energy: a baseline plus a gated environment residual. -/
def localEnergy (base env : α → ℝ) (gate : ℝ) (i : α) : ℝ :=
  base i + gate * env i

/-- Total energy is the sum of atomic contributions. -/
def totalEnergy (base env : α → ℝ) (gate : ℝ) : ℝ :=
  ∑ i, localEnergy base env gate i

/-- Setting the environment gate to zero exactly recovers the baseline. -/
theorem zero_gate_recovers_baseline
    (base env : α → ℝ) :
    totalEnergy base env 0 = ∑ i, base i := by
  simp [totalEnergy, localEnergy]

/-- Reindexing a finite sum by a permutation leaves total energy unchanged. -/
theorem finite_sum_permutation_invariant
    (f : α → ℝ) (σ : Equiv.Perm α) :
    (∑ i, f (σ i)) = ∑ i, f i := by
  exact Equiv.sum_comp σ f

/-- A per-atom energy model inherits permutation invariance from its
    per-atom contributions being reindexed consistently. -/
theorem total_energy_permutation_invariant
    (base env : α → ℝ) (gate : ℝ) (σ : Equiv.Perm α) :
    (∑ i, localEnergy base env gate (σ i)) =
      totalEnergy base env gate := by
  rw [totalEnergy]
  exact finite_sum_permutation_invariant
    (fun i => localEnergy base env gate i) σ

/-- Energy differences are unchanged by an arbitrary additive energy zero. -/
theorem energy_difference_shift_invariant
    (E : α → ℝ) (c : ℝ) (a b : α) :
    ((E b + c) - (E a + c)) = E b - E a := by
  ring

/-- Energy differences around a three-edge closed cycle telescope to zero. -/
theorem three_state_cycle_closes
    (E : α → ℝ) (a b c : α) :
    (E b - E a) + (E c - E b) + (E a - E c) = 0 := by
  ring

end APUFLite


namespace APUFLite.DerivativeContract

/-- Conservative force from the derivative of one scalar energy slice. -/
def conservativeForce (E : ℝ → ℝ) (x : ℝ) : ℝ := - deriv E x

/-- Tensile-positive stress from the volume-normalized strain derivative. -/
def tensileStress (Estrain : ℝ → ℝ) (volume eps : ℝ) : ℝ :=
  deriv Estrain eps / volume

theorem force_is_negative_energy_derivative (E : ℝ → ℝ) (x : ℝ) :
    conservativeForce E x = - deriv E x := rfl

theorem stress_is_energy_strain_derivative (Estrain : ℝ → ℝ) (volume eps : ℝ) :
    tensileStress Estrain volume eps = deriv Estrain eps / volume := rfl

end APUFLite.DerivativeContract


/-! ## Distance-only environment invariance

This abstract lemma captures the geometric core: a descriptor built from
pairwise distances and unchanged species labels is invariant under a
distance-preserving coordinate map. Euclidean rigid motions satisfy this
hypothesis.
-/
namespace APUFLite.Geometry

variable {Point Atom Species : Type*}
variable [Fintype Atom] [DecidableEq Atom]

def radialContribution
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (position : Atom → Point)
    (species : Atom → Species)
    (i j : Atom) : ℝ :=
  radial (dist (position i) (position j)) * speciesWeight (species j)

def radialEnvironment
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (position : Atom → Point)
    (species : Atom → Species)
    (i : Atom) : ℝ :=
  ∑ j, radialContribution dist radial speciesWeight position species i j

theorem radialEnvironment_invariant
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (position : Atom → Point)
    (species : Atom → Species)
    (T : Point → Point)
    (hT : ∀ x y, dist (T x) (T y) = dist x y)
    (i : Atom) :
    radialEnvironment dist radial speciesWeight
      (fun j => T (position j)) species i =
    radialEnvironment dist radial speciesWeight position species i := by
  unfold radialEnvironment radialContribution
  apply Finset.sum_congr rfl
  intro j hj
  rw [hT]

end APUFLite.Geometry
