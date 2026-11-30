import Mathlib

/-!
# APUF Foundation: finite atom configurations

A configuration stores atom positions and element/species labels.
The atom index type is abstract; finite systems instantiate it with `Fin N`.
-/

universe u v w

namespace APUF.Foundation

structure AtomicConfig (Atom : Type u) (Species : Type v) (Point : Type w) where
  position : Atom → Point
  element : Atom → Species

def relabelConfig {Atom : Type u} {Species : Type v} {Point : Type w}
    (σ : Equiv.Perm Atom) (cfg : AtomicConfig Atom Species Point) :
    AtomicConfig Atom Species Point where
  position := fun i => cfg.position (σ i)
  element := fun i => cfg.element (σ i)

end APUF.Foundation
