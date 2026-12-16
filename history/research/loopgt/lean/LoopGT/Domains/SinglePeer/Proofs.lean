module

public import LoopGT.Domains.SinglePeer.Statements
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Algebra.BigOperators.Ring.Finset

@[expose] public noncomputable section

namespace LoopGT.SinglePeer

theorem familyNonempty : Stmt_nonempty := by
  -- Four standardized rows with candidate (-1, 1, -1, 1), peer (-1, -1, 1, 1),
  -- response equal to the candidate, and ridge penalty √4 = 2.
  let p : Panel := ⟨1, 1, 6, fun _ ↦ 6, fun _ ↦ 0, fun _ ↦ 4, fun _ _ ↦ 0⟩
  refine ⟨p, ?_, trivial⟩
  change 0 < p.h ∧ 0 < p.c ∧ 0 < p.diag ∧ ∀ k, 0 < p.peerDiag k ∧ 0 < curvature p k
  norm_num [p, curvature]

theorem peerBound_proof : Stmt_peerBound := by
  refine ⟨familyNonempty, ?_⟩
  intro p hp _
  obtain ⟨hh, _, ha, hk⟩ := hp
  have hpos : (0 : ℝ) < p.h := by exact_mod_cast hh
  have mg : 0 ≤ marginal p := div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) ha.le
  have gg (k : Fin p.h) : 0 ≤ gain p k :=
    div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (hk k).2.le
  let orth := Finset.univ.filter (fun k ↦ p.cross k = 0)
  have partition : orth.card + (correlated p).card = p.h := by
    simpa [orth, correlated] using
      (Finset.univ : Finset (Fin p.h)).card_filter_add_card_filter_not (fun k ↦ p.cross k = 0)
  have partition' : (orth.card : ℝ) + (correlated p).card = p.h := by exact_mod_cast partition
  have base : (1 - ((correlated p).card : ℝ) / p.h) * marginal p =
      orth.card * marginal p / p.h := by field_simp; nlinarith [partition']
  have orth_sum : (orth.card : ℝ) * marginal p = ∑ k ∈ orth, gain p k := by
    calc
      _ = ∑ _k ∈ orth, marginal p := by simp
      _ = _ := Finset.sum_congr rfl fun k h ↦ by
        have hz : p.cross k = 0 := (Finset.mem_filter.mp h).2
        simp [gain, marginal, residual, curvature, hz]
  have bound : (orth.card : ℝ) * marginal p ≤ ∑ k, gain p k := by
    rw [orth_sum]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ ↦ gg k
  refine ⟨le_min ?_ ?_, min_le_left _ _⟩
  · exact mul_le_of_le_one_left mg (sub_le_self _ (div_nonneg (Nat.cast_nonneg _) hpos.le))
  · rw [base]
    exact div_le_div_of_nonneg_right bound hpos.le

/-- Complete the two squares at a single response coordinate. -/
private theorem squares (a d x b e u v : ℝ) (hd : d ≠ 0) (hs : a - x^2/d ≠ 0) :
    a*u^2 + 2*x*u*v + d*v^2 - 2*(b*u+e*v) =
      d * (v - (e-x*u)/d)^2 + (a-x^2/d) * (u-(b-(x/d)*e)/(a-x^2/d))^2 -
        e^2/d - (b-(x/d)*e)^2/(a-x^2/d) := by
  have complete (s r t : ℝ) (hne : s ≠ 0) :
      s * (t-r/s)^2 = s*t^2 - 2*r*t + r^2/s := by
    field_simp [hne]
    ring
  rw [complete d _ _ hd, complete _ _ _ hs]
  ring_nf

theorem schurGain_proof : Stmt_schurGain := by
  refine ⟨familyNonempty, ?_⟩
  intro p hp _ k
  obtain ⟨_, _, _, hk⟩ := hp
  obtain ⟨hd, hs⟩ := hk k
  let v₀ := fun i ↦ p.peerResponse k i / p.peerDiag k
  let u₁ := fun i ↦ residual p k i / curvature p k
  let v₁ := fun i ↦ (p.peerResponse k i - p.cross k * u₁ i) / p.peerDiag k
  have complete (i : Fin p.c) (u v : ℝ) :
      pairLoss p k i u v =
        p.peerDiag k * (v - (p.peerResponse k i - p.cross k * u) / p.peerDiag k)^2 +
        curvature p k * (u - u₁ i)^2 -
        (p.peerResponse k i)^2 / p.peerDiag k - (residual p k i)^2 / curvature p k :=
    squares _ _ _ _ _ _ _ hd.ne' hs.ne'
  have joint (i : Fin p.c) : pairLoss p k i (u₁ i) (v₁ i) =
      -((p.peerResponse k i)^2 / p.peerDiag k) - (residual p k i)^2 / curvature p k := by
    simp [complete, v₁]
  have single (i : Fin p.c) (v : ℝ) : pairLoss p k i 0 v =
      p.peerDiag k * (v - v₀ i)^2 - (p.peerResponse k i)^2 / p.peerDiag k := by
    simp [pairLoss, v₀]
    field_simp [hd.ne']
    ring
  refine ⟨v₀, u₁, v₁, ?_, ?_, ?_⟩
  · intro v
    apply Finset.sum_le_sum
    intro i _
    rw [single, single]
    simp only [sub_self, zero_pow (by decide : 2 ≠ 0), mul_zero]
    linarith [mul_nonneg hd.le (sq_nonneg (v i - v₀ i))]
  · intro u v
    apply Finset.sum_le_sum
    intro i _
    rw [joint, complete]
    linarith [mul_nonneg hd.le (sq_nonneg
      (v i - (p.peerResponse k i - p.cross k * u i) / p.peerDiag k)),
      mul_nonneg hs.le (sq_nonneg (u i - u₁ i))]
  · change _ = (∑ i, (residual p k i)^2) / curvature p k
    rw [← Finset.sum_sub_distrib, div_eq_mul_inv, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    simp [single, joint, div_eq_mul_inv]

end LoopGT.SinglePeer
