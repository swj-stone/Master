import LoopGT.Domains.SinglePeer.Setup
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A correlation-dependent lower bound on the finite-panel score in the paper.
The input is the archived domain's real-valued ridge sufficient statistics. -/

open LoopGT.SinglePeer

namespace SinglePeerValidation

noncomputable section

private abbrev vec {c : ℕ} (x : Fin c → ℝ) : EuclideanSpace ℝ (Fin c) := WithLp.toLp 2 x

/-- The candidate's feature-response cross-products scaled by its ridge norm. -/
def candidate (p : Panel) : EuclideanSpace ℝ (Fin p.c) :=
  (Real.sqrt p.diag)⁻¹ • vec p.response

/-- The peer's feature-response cross-products scaled by its ridge norm. -/
def peer (p : Panel) (k : Fin p.h) : EuclideanSpace ℝ (Fin p.c) :=
  (Real.sqrt (p.peerDiag k))⁻¹ • vec (p.peerResponse k)

/-- Off-diagonal Gram entry normalized by the two ridge-adjusted norms. -/
def ridgeCorrelation (p : Panel) (k : Fin p.h) : ℝ :=
  p.cross k / (Real.sqrt p.diag * Real.sqrt (p.peerDiag k))

theorem marginal_eq_norm_sq (p : Panel) (hp : family.valid p) :
    marginal p = ‖candidate p‖ ^ 2 := by
  have ha := hp.2.2.1
  rw [candidate, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (Real.sqrt_pos.2 ha)),
    mul_pow, inv_pow, Real.sq_sqrt ha.le, EuclideanSpace.real_norm_sq_eq]
  change (∑ i, p.response i ^ 2) / p.diag = _ * (∑ i, p.response i ^ 2)
  ring

theorem normalized_curvature (p : Panel) (hp : family.valid p) (k : Fin p.h) :
    1 - ridgeCorrelation p k ^ 2 = curvature p k / p.diag := by
  let a := Real.sqrt p.diag
  let d := Real.sqrt (p.peerDiag k)
  have ha : 0 < a := Real.sqrt_pos.2 hp.2.2.1
  have hd : 0 < d := Real.sqrt_pos.2 (hp.2.2.2 k).1
  have ha2 : a ^ 2 = p.diag := Real.sq_sqrt hp.2.2.1.le
  have hd2 : d ^ 2 = p.peerDiag k := Real.sq_sqrt (hp.2.2.2 k).1.le
  change 1 - (p.cross k / (a * d)) ^ 2 = (p.diag - p.cross k ^ 2 / p.peerDiag k) / p.diag
  rw [← ha2, ← hd2]
  field_simp [ha.ne', hd.ne']

/-- Normalizing the two features converts the original Schur gain to a vector-norm ratio. -/
theorem gain_eq_normalized (p : Panel) (hp : family.valid p) (k : Fin p.h) :
    gain p k = ‖candidate p - ridgeCorrelation p k • peer p k‖ ^ 2 /
      (1 - ridgeCorrelation p k ^ 2) := by
  let a := Real.sqrt p.diag
  let d := Real.sqrt (p.peerDiag k)
  have ha : 0 < a := Real.sqrt_pos.2 hp.2.2.1
  have hd : 0 < d := Real.sqrt_pos.2 (hp.2.2.2 k).1
  have ha2 : a ^ 2 = p.diag := Real.sq_sqrt hp.2.2.1.le
  have hd2 : d ^ 2 = p.peerDiag k := Real.sq_sqrt (hp.2.2.2 k).1.le
  have hv : candidate p - ridgeCorrelation p k • peer p k = a⁻¹ • vec (residual p k) := by
    ext i
    change a⁻¹ * p.response i - (p.cross k / (a * d)) * (d⁻¹ * p.peerResponse k i) =
      a⁻¹ * (p.response i - (p.cross k / p.peerDiag k) * p.peerResponse k i)
    rw [← hd2]
    field_simp [ha.ne', hd.ne']
  rw [hv, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr ha), mul_pow, inv_pow, ha2,
    EuclideanSpace.real_norm_sq_eq, normalized_curvature p hp k]
  change (∑ i, residual p k i ^ 2) / curvature p k =
    p.diag⁻¹ * (∑ i, residual p k i ^ 2) / (curvature p k / p.diag)
  field_simp [hp.2.2.1.ne', (hp.2.2.2 k).2.ne']

/-- Per-peer lower bound obtained from the reverse triangle inequality. -/
def correlationFloor (p : Panel) (k : Fin p.h) : ℝ :=
  (‖candidate p‖ - |ridgeCorrelation p k| * ‖peer p k‖) ^ 2 / (1 - ridgeCorrelation p k ^ 2)

theorem floor_le_gain (p : Panel) (hp : family.valid p) (k : Fin p.h) :
    correlationFloor p k ≤ gain p k := by
  have hc : 0 < 1 - ridgeCorrelation p k ^ 2 := by
    rw [normalized_curvature p hp k]
    exact div_pos (hp.2.2.2 k).2 hp.2.2.1
  rw [correlationFloor, gain_eq_normalized p hp k]
  apply div_le_div_of_nonneg_right _ hc.le
  have h := abs_norm_sub_norm_le (candidate p) (ridgeCorrelation p k • peer p k)
  have hs := (sq_le_sq₀ (abs_nonneg _) (norm_nonneg _)).2 h
  simpa only [sq_abs, norm_smul, Real.norm_eq_abs] using hs

def panelFloor (p : Panel) : ℝ :=
  min (marginal p) ((∑ k, correlationFloor p k) / p.h)

/-- The new panel floor dominates the paper's count-only bound and bounds the actual score. -/
theorem panel_bounds (p : Panel) (hp : family.valid p) :
    (1 - ((correlated p).card : ℝ) / p.h) * marginal p ≤ panelFloor p ∧
      panelFloor p ≤ score p := by
  have hh : (0 : ℝ) < p.h := by exact_mod_cast hp.1
  have hm : 0 ≤ marginal p := by rw [marginal_eq_norm_sq p hp]; exact sq_nonneg _
  have hf (k : Fin p.h) : 0 ≤ correlationFloor p k := by
    unfold correlationFloor
    rw [normalized_curvature p hp k]
    exact div_nonneg (sq_nonneg _) (div_nonneg (hp.2.2.2 k).2.le hp.2.2.1.le)
  let orth := Finset.univ.filter (fun k ↦ p.cross k = 0)
  have card : orth.card + (correlated p).card = p.h := by
    simpa [orth, correlated] using
      (Finset.univ : Finset (Fin p.h)).card_filter_add_card_filter_not (fun k ↦ p.cross k = 0)
  have card' : (orth.card : ℝ) + (correlated p).card = p.h := by exact_mod_cast card
  have heq : (1 - ((correlated p).card : ℝ) / p.h) * marginal p =
      (orth.card : ℝ) * marginal p / p.h := by field_simp; nlinarith [card']
  have hs : (orth.card : ℝ) * marginal p = ∑ k ∈ orth, correlationFloor p k := by
    calc
      _ = ∑ _k ∈ orth, marginal p := by simp
      _ = _ := Finset.sum_congr rfl fun k hk ↦ by
        have hz : p.cross k = 0 := (Finset.mem_filter.mp hk).2
        simp [correlationFloor, ridgeCorrelation, hz, marginal_eq_norm_sq p hp]
  constructor
  · apply le_min
    · exact mul_le_of_le_one_left hm (sub_le_self _ (div_nonneg (Nat.cast_nonneg _) hh.le))
    · rw [heq, hs]
      apply div_le_div_of_nonneg_right _ hh.le
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ ↦ hf k
  · exact le_min (min_le_left _ _) ((min_le_right _ _).trans (div_le_div_of_nonneg_right
      (Finset.sum_le_sum fun k _ ↦ floor_le_gain p hp k) hh.le))

#print axioms marginal_eq_norm_sq
#print axioms normalized_curvature
#print axioms gain_eq_normalized
#print axioms floor_le_gain
#print axioms panel_bounds

end
end SinglePeerValidation
