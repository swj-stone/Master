module

public import LoopGT.Domains.SinglePeer.Claims.MiddleWindow
import Mathlib.Tactic.Linarith

namespace LoopGT.SinglePeer.MiddleWindow

private theorem choose (x y : ℝ) : branch x y = 1 ↔ 0 < x ∧ y ≤ x := by
  by_cases hx : 0 < x
  · simp [branch, hx, max_eq_right hx.le]
  · unfold branch
    split <;> simp [hx]

public theorem middleWindow : Stmt_middleWindow := by
  intro a b l h ha hab hl _hh
  have hd : 0 < b-a := sub_pos.mpr hab
  have interval : ∀ t : ℝ, branch (t*a-l) (t*b-(h+l)) = 1 ↔ l/a < t ∧ t ≤ h/(b-a) := by
    intro t
    rw [choose, div_lt_iff₀ ha, le_div_iff₀ hd, mul_sub]
    constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith
  refine ⟨interval, ?_⟩
  rw [← div_lt_div_iff₀ ha hd]
  constructor
  · rintro ⟨t, _, ht⟩
    obtain ⟨lo, hi⟩ := (interval t).mp ht
    exact lt_of_lt_of_le lo hi
  · intro gap
    exact ⟨h/(b-a), (div_nonneg hl ha.le).trans gap.le, (interval _).mpr ⟨gap, le_rfl⟩⟩

end LoopGT.SinglePeer.MiddleWindow
