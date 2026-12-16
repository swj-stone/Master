module

public import LoopGT.Domains.SinglePeer.Setup

@[expose] public noncomputable section
namespace LoopGT.SinglePeer.MiddleWindow

/-- Branch indices in V16 after screening, in order of increasing deletion count.
The three alternatives are distinct when at least two deletions are offered. -/
def branch (small large : ℝ) : ℕ :=
  if large > max 0 small then 2 else if small > 0 then 1 else 0

/-- Characterize the intermediate width. A price scale multiplies both rewards.
The lower endpoint is open and the upper endpoint is closed. The second equivalence
tests whether *any* nonnegative scale can select the intermediate width. -/
def Stmt_middleWindow : Prop :=
  ∀ (a b l h : ℝ), 0 < a → a < b → 0 ≤ l → 0 ≤ h →
    (∀ t : ℝ, branch (t*a-l) (t*b-(h+l)) = 1 ↔ l/a < t ∧ t ≤ h/(b-a)) ∧
    ((∃ t : ℝ, 0 ≤ t ∧ branch (t*a-l) (t*b-(h+l)) = 1) ↔ l*(b-a) < h*a)

end LoopGT.SinglePeer.MiddleWindow
