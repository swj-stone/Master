module

public import LoopGT.Domains.SinglePeer.Claims.TailEnergy
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace LoopGT.SinglePeer.TailEnergy

variable {n : ℕ}

private theorem orth (x q u : Fin n → ℝ) (hu : dot q u = 0) :
    dot (step x q) u = dot x u := by
  have expand : dot (step x q) u = dot x u - dot x q * dot q u := by
    unfold step dot
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ ↦ by ring
  rw [expand, hu, mul_zero, sub_zero]

private theorem energy (x q : Fin n → ℝ) (hq : usable q) :
    dot x x - dot (step x q) (step x q) = dot x q ^ 2 := by
  rcases hq with rfl | hq
  · simp [step, dot]
  have expand : dot (step x q) (step x q) =
      dot x x - (2 * dot x q) * dot x q + dot x q ^ 2 * dot q q := by
    unfold step dot
    rw [Finset.mul_sum _ _ ((∑ i, x i * q i) ^ 2),
      Finset.mul_sum _ _ (2 * (∑ i, x i * q i)),
      ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ ↦ by ring
  rw [expand, hq]
  ring

public theorem tailEnergy : Stmt_tailEnergy := by
  intro n y r h l hy hr hh hl hrh hrl hhl x z u
  have er := energy y r hr
  have eh := energy x h hh
  have el := energy z l hl
  rw [show dot x h = dot y h from orth y r h hrh] at eh
  rw [show dot z l = dot x l from orth x h l hhl, show dot x l = dot y l from
    orth y r l hrl] at el
  change dot y y - dot x x = _ at er
  change dot x x - dot z z = _ at eh
  change dot z z - dot u u = _ at el
  have both : dot x x - dot u u = dot y h ^ 2 + dot y l ^ 2 := by linarith
  refine ⟨by rw [el], by rw [both], (div_le_one hy).mpr ?_⟩
  have hu : 0 ≤ dot u u := Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (u i)
  linarith [sq_nonneg (dot y r)]

end LoopGT.SinglePeer.TailEnergy
