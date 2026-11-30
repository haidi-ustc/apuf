import APUF.Foundation.Config

/-!
# Radial environment invariance

The environment descriptor depends on pair distances and species labels.
The theorem is stated for an arbitrary distance-preserving map. Euclidean
translations and orthogonal transformations are instances of this hypothesis.
-/

universe u v w

namespace APUF.Geometry

open APUF.Foundation

def radialPair {Atom Species Point : Type*}
    [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (i j : Atom) : ℝ :=
  if j = i then 0
  else radial (dist (cfg.position i) (cfg.position j)) *
       speciesWeight (cfg.element j)

def radialEnvironment {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (i : Atom) : ℝ :=
  ∑ j, radialPair dist radial speciesWeight cfg i j

def transformConfig {Atom Species Point : Type*}
    (T : Point → Point)
    (cfg : AtomicConfig Atom Species Point) :
    AtomicConfig Atom Species Point where
  position := fun i => T (cfg.position i)
  element := cfg.element

theorem radialPair_isometry
    {Atom Species Point : Type*}
    [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (T : Point → Point)
    (hT : ∀ x y, dist (T x) (T y) = dist x y)
    (i j : Atom) :
    radialPair dist radial speciesWeight (transformConfig T cfg) i j =
      radialPair dist radial speciesWeight cfg i j := by
  simp [radialPair, transformConfig, hT]

theorem radialEnvironment_isometry
    {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (T : Point → Point)
    (hT : ∀ x y, dist (T x) (T y) = dist x y)
    (i : Atom) :
    radialEnvironment dist radial speciesWeight
      (transformConfig T cfg) i =
    radialEnvironment dist radial speciesWeight cfg i := by
  classical
  unfold radialEnvironment
  apply Finset.sum_congr rfl
  intro j hj
  exact radialPair_isometry dist radial speciesWeight cfg T hT i j


def relabelConfig {Atom Species Point : Type*}
    (σ : Equiv.Perm Atom)
    (cfg : AtomicConfig Atom Species Point) :
    AtomicConfig Atom Species Point where
  position := fun i => cfg.position (σ i)
  element := fun i => cfg.element (σ i)

theorem radialEnvironment_relabel
    {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (σ : Equiv.Perm Atom)
    (i : Atom) :
    radialEnvironment dist radial speciesWeight
      (relabelConfig σ cfg) i =
    radialEnvironment dist radial speciesWeight cfg (σ i) := by
  classical
  unfold radialEnvironment
  calc
    (∑ j, radialPair dist radial speciesWeight (relabelConfig σ cfg) i j)
      =
    (∑ j, radialPair dist radial speciesWeight cfg (σ i) (σ j)) := by
      apply Finset.sum_congr rfl
      intro j hj
      by_cases hji : j = i
      · subst j
        simp [radialPair, relabelConfig]
      · have hσ : σ j ≠ σ i := by
          intro hEq
          exact hji (σ.injective hEq)
        simp [radialPair, relabelConfig, hji, hσ]
    _ = (∑ j, radialPair dist radial speciesWeight cfg (σ i) j) := by
      exact Equiv.sum_comp σ
        (fun j => radialPair dist radial speciesWeight cfg (σ i) j)

def radialAtomicEnergy {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (readout : Species → ℝ → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (i : Atom) : ℝ :=
  readout (cfg.element i)
    (radialEnvironment dist radial speciesWeight cfg i)

def radialTotalEnergy {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (readout : Species → ℝ → ℝ)
    (cfg : AtomicConfig Atom Species Point) : ℝ :=
  ∑ i, radialAtomicEnergy dist radial speciesWeight readout cfg i

theorem radialTotalEnergy_permutation_invariant
    {Atom Species Point : Type*}
    [Fintype Atom] [DecidableEq Atom]
    (dist : Point → Point → ℝ)
    (radial : ℝ → ℝ)
    (speciesWeight : Species → ℝ)
    (readout : Species → ℝ → ℝ)
    (cfg : AtomicConfig Atom Species Point)
    (σ : Equiv.Perm Atom) :
    radialTotalEnergy dist radial speciesWeight readout
      (relabelConfig σ cfg) =
    radialTotalEnergy dist radial speciesWeight readout cfg := by
  classical
  unfold radialTotalEnergy
  calc
    (∑ i, radialAtomicEnergy dist radial speciesWeight readout
      (relabelConfig σ cfg) i)
      =
    (∑ i, radialAtomicEnergy dist radial speciesWeight readout cfg (σ i)) := by
      apply Finset.sum_congr rfl
      intro i hi
      change
        readout (cfg.element (σ i))
          (radialEnvironment dist radial speciesWeight
            (relabelConfig σ cfg) i) =
        readout (cfg.element (σ i))
          (radialEnvironment dist radial speciesWeight cfg (σ i))
      rw [radialEnvironment_relabel]
    _ = (∑ i, radialAtomicEnergy dist radial speciesWeight readout cfg i) := by
      exact Equiv.sum_comp σ
        (fun i => radialAtomicEnergy dist radial speciesWeight readout cfg i)

end APUF.Geometry
