import Mathlib

/-!
# Low-rank complexity bounds used by APUF

Counts here describe the declared projection tables and edge-wise projection
multiply-add scale. They are transparent proxy counts, not a wall-clock speed
theorem. Kernel launch, memory traffic, neighbor construction and force/stress
higher-order autograd must still be benchmarked.
-/

namespace APUF.Complexity

/-- Per-species low-rank projection-table parameter count. -/
def lowRankProjectionParams (species width rank : ℕ) : ℕ :=
  species * width * rank

/-- Per-species full-width square projection-table parameter count. -/
def fullProjectionParams (species width : ℕ) : ℕ :=
  species * width * width

/-- Edge-wise scalar projection multiply count proxy. -/
def lowRankEdgeOps (edges rank : ℕ) : ℕ :=
  edges * rank

/-- Full-width edge projection multiply count proxy. -/
def fullEdgeOps (edges width : ℕ) : ℕ :=
  edges * width

theorem lowRank_params_le_full
    (species width rank : ℕ)
    (hr : rank ≤ width) :
    lowRankProjectionParams species width rank ≤
      fullProjectionParams species width := by
  unfold lowRankProjectionParams fullProjectionParams
  exact Nat.mul_le_mul_left (species * width) hr

theorem lowRank_edge_ops_le_full
    (edges width rank : ℕ)
    (hr : rank ≤ width) :
    lowRankEdgeOps edges rank ≤ fullEdgeOps edges width := by
  unfold lowRankEdgeOps fullEdgeOps
  exact Nat.mul_le_mul_left edges hr

theorem lowRank_params_strictly_smaller
    (species width rank : ℕ)
    (hspecies : 0 < species)
    (hwidth : 0 < width)
    (hr : rank < width) :
    lowRankProjectionParams species width rank <
      fullProjectionParams species width := by
  unfold lowRankProjectionParams fullProjectionParams
  have hleft : 0 < species * width := Nat.mul_pos hspecies hwidth
  exact Nat.mul_lt_mul_of_pos_left hr hleft

theorem lowRank_edge_ops_strictly_smaller
    (edges width rank : ℕ)
    (hedges : 0 < edges)
    (hr : rank < width) :
    lowRankEdgeOps edges rank < fullEdgeOps edges width := by
  unfold lowRankEdgeOps fullEdgeOps
  exact Nat.mul_lt_mul_of_pos_left hr hedges

end APUF.Complexity
