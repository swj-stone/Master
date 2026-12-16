import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Exact arithmetic for the effective number of peer weights. The head has weight sum
`s` and squared sum `q`. The unobserved sums `x,y` are bounded above by `u,v`. -/

namespace AdaptivePeers

/-- Marginal scores give weight upper bounds before conditional products are known. -/
theorem weight_mono {a b c : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 < c) :
    a ^ 2 / (a + c) ≤ b ^ 2 / (b + c) := by
  apply (div_le_div_iff₀ (add_pos_of_nonneg_of_pos ha hc)
    (add_pos_of_nonneg_of_pos (ha.trans hab) hc)).mpr
  have hb := ha.trans hab
  have hn : 0 ≤ a * b + c * (a + b) :=
    add_nonneg (mul_nonneg ha hb) (mul_nonneg hc.le (add_nonneg ha hb))
  linarith only [mul_nonneg (sub_nonneg.mpr hab) hn]

/-- A sufficient bound on how fast the squared sum of tail weights can grow. -/
theorem square_growth {ι : Type*} (t : Finset ι) (a b : ι → ℝ) (M : ℝ)
    (ha : ∀ i ∈ t, a i ≤ b i) (hb : ∀ i ∈ t, b i ≤ M) :
    (∑ i ∈ t, b i ^ 2) - (∑ i ∈ t, a i ^ 2) ≤
      2 * M * ((∑ i ∈ t, b i) - (∑ i ∈ t, a i)) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  have h : b i + a i ≤ 2 * M := by linarith [ha i hi, hb i hi]
  rw [sq_sub_sq]
  exact mul_le_mul_of_nonneg_right h (sub_nonneg.mpr (ha i hi))

/-- Conservative enclosure with no small-tail assumption. -/
theorem enclosure {s q x y u v : ℝ} (hs : 0 ≤ s) (hq : 0 < q)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hu : x ≤ u) (hv : y ≤ v) :
    s ^ 2 / (q + v) ≤ (s + x) ^ 2 / (q + y) ∧
    (s + x) ^ 2 / (q + y) ≤ (s + u) ^ 2 / q := by
  constructor
  · exact div_le_div₀ (sq_nonneg _) (pow_le_pow_left₀ hs (le_add_of_nonneg_right hx) 2)
      (add_pos_of_pos_of_nonneg hq hy) (by linarith)
  · exact div_le_div₀ (sq_nonneg _)
      (pow_le_pow_left₀ (add_nonneg hs hx) (by linarith) 2)
      hq (le_add_of_nonneg_right hy)

private theorem step {s q x y M : ℝ} (hs : 0 ≤ s) (hq : 0 < q)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hsmall : M * s ≤ q) (hinc : y ≤ 2 * M * x) :
    s ^ 2 / q ≤ (s + x) ^ 2 / (q + y) := by
  apply (div_le_div_iff₀ hq (add_pos_of_pos_of_nonneg hq hy)).mpr
  have h₁ := mul_le_mul_of_nonneg_left hinc (sq_nonneg s)
  have h₂ := mul_le_mul_of_nonneg_right hsmall (mul_nonneg hs hx)
  linarith only [h₁, h₂, mul_nonneg (sq_nonneg x) hq.le]

/-- Monotone endpoints when M bounds every tail weight and M(s+u) ≤ q. -/
theorem tight_enclosure {s q x y u v M : ℝ} (hs : 0 ≤ s) (hq : 0 < q)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hu : x ≤ u) (hv : y ≤ v) (hM : 0 ≤ M)
    (hsmall : M * (s + u) ≤ q) (hlo : y ≤ 2 * M * x)
    (hhi : v - y ≤ 2 * M * (u - x)) :
    s ^ 2 / q ≤ (s + x) ^ 2 / (q + y) ∧
    (s + x) ^ 2 / (q + y) ≤ (s + u) ^ 2 / (q + v) := by
  have hm : M * (s + x) ≤ q :=
    (mul_le_mul_of_nonneg_left (show s + x ≤ s + u by linarith) hM).trans hsmall
  constructor
  · exact step hs hq hx hy
      ((mul_le_mul_of_nonneg_left (le_add_of_nonneg_right hx) hM).trans hm) hlo
  · have h := step (add_nonneg hs hx) (add_pos_of_pos_of_nonneg hq hy)
      (sub_nonneg.mpr hu) (sub_nonneg.mpr hv) (hm.trans (le_add_of_nonneg_right hy)) hhi
    rwa [show s + x + (u - x) = s + u by ring, show q + y + (v - y) = q + v by ring] at h

/-- An interval contained in one ceiling bin fixes the adaptive integer width. -/
theorem width_eq {lo r hi : ℝ} (hlo : lo ≤ r) (hhi : r ≤ hi)
    (same : ⌈lo⌉₊ = ⌈hi⌉₊) : ⌈r⌉₊ = ⌈lo⌉₊ :=
  le_antisymm ((Nat.ceil_mono hhi).trans same.ge) (Nat.ceil_mono hlo)

/-- If K evaluated scores beat a tail upper bound, no top-K choice includes that tail. -/
theorem exclude_tail {ι : Type*} {score : ι → ℝ} {head chosen : Finset ι} {cap : ℝ}
    (size : chosen.card ≤ head.card) (high : ∀ i ∈ head, cap < score i)
    (top : ∀ i ∈ chosen, ∀ j, j ∉ chosen → score j ≤ score i)
    {t : ι} (low : score t ≤ cap) : t ∉ chosen := by
  intro ht
  have sub : head ⊆ chosen := by
    intro j hj
    by_contra hn
    exact (not_lt_of_ge ((top t ht j hn).trans low)) (high j hj)
  have heq := Finset.eq_of_subset_of_card_le sub size
  exact (not_lt_of_ge low) (high t (heq.symm ▸ ht))

end AdaptivePeers

#print axioms AdaptivePeers.weight_mono
#print axioms AdaptivePeers.square_growth
#print axioms AdaptivePeers.enclosure
#print axioms AdaptivePeers.tight_enclosure
#print axioms AdaptivePeers.width_eq
#print axioms AdaptivePeers.exclude_tail
