module

public import LoopGT.Domains.SinglePeer.Setup

@[expose] public noncomputable section
namespace LoopGT.SinglePeer.TailEnergy

def dot {n : ℕ} (x q : Fin n → ℝ) : ℝ := ∑ i, x i * q i

/-- Subtract the projection onto one retained unit direction. -/
def step {n : ℕ} (x q : Fin n → ℝ) : Fin n → ℝ := fun i ↦ x i - dot x q * q i

/-- An omitted direction contributes exactly zero. -/
def usable {n : ℕ} (q : Fin n → ℝ) : Prop := q = 0 ∨ dot q q = 1

/-- Normalized residual increases for removing the last direction and then both tail
directions. The core, high and low directions must already be mutually orthogonal
and normalized or omitted. Only the compressed in-sample projection is covered. -/
def Stmt_tailEnergy : Prop :=
  ∀ {n : ℕ} (y r h l : Fin n → ℝ), 0 < dot y y →
    usable r → usable h → usable l → dot r h = 0 → dot r l = 0 → dot h l = 0 →
    let x := step y r
    let z := step x h
    let u := step z l
    (dot z z - dot u u) / dot y y = dot y l ^ 2 / dot y y ∧
    (dot x x - dot u u) / dot y y = (dot y h ^ 2 + dot y l ^ 2) / dot y y ∧
    (dot y h ^ 2 + dot y l ^ 2) / dot y y ≤ 1

end LoopGT.SinglePeer.TailEnergy
