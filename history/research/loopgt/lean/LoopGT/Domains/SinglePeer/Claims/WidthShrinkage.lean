module

public import LoopGT.Domains.SinglePeer.Setup
public import Mathlib.Algebra.Order.Archimedean.Real.Basic

@[expose] public noncomputable section
open scoped BigOperators
namespace LoopGT.SinglePeer.WidthShrinkage

/-- At fixed nonnegative scores and strictly positive reference, with nonzero
denominators, the adjusted effective width cannot exceed the unadjusted width. -/
def Stmt_widthShrinkage : Prop :=
  ∀ {n : ℕ} (s : Fin n → ℝ) (b : ℝ),
    (∀ i, 0 ≤ s i) → 0 < b →
    0 < ∑ i, (s i)^2 → 0 < ∑ i, ((s i)^2 / (s i + b))^2 →
    ⌈(∑ i, (s i)^2 / (s i+b))^2 / (∑ i, ((s i)^2 / (s i+b))^2)⌉₊ ≤
    ⌈(∑ i, s i)^2 / (∑ i, (s i)^2)⌉₊

end LoopGT.SinglePeer.WidthShrinkage
