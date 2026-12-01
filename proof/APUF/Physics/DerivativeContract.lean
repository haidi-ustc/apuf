import Mathlib

/-!
# Energy-first force and stress contract

The definitions encode the model contract: forces and stress are derivatives
of the same scalar energy. This file does not claim that a neural implementation
has been proven to compute those derivatives; that correspondence is tested
through automatic differentiation and finite differences.
-/

namespace APUF.Physics

/-- Conservative force along one Cartesian coordinate. -/
noncomputable def conservativeForce (energy : ℝ → ℝ) (x : ℝ) : ℝ :=
  - deriv energy x

/-- Tensile-positive stress along one scalar strain coordinate. -/
noncomputable def tensileStress
    (strainedEnergy : ℝ → ℝ) (volume strain : ℝ) : ℝ :=
  deriv strainedEnergy strain / volume

theorem force_is_negative_energy_derivative
    (energy : ℝ → ℝ) (x : ℝ) :
    conservativeForce energy x = - deriv energy x := by
  rfl

theorem stress_is_strain_derivative
    (strainedEnergy : ℝ → ℝ) (volume strain : ℝ) :
    tensileStress strainedEnergy volume strain =
      deriv strainedEnergy strain / volume := by
  rfl

theorem force_sign_recovery
    (energy : ℝ → ℝ) (x : ℝ) :
    - conservativeForce energy x = deriv energy x := by
  simp [conservativeForce]

end APUF.Physics
