import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.Mul
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Sharp occupancy width for the two selector branches with more than 32 columns. -/

namespace Occupancy

noncomputable section

open Finset

/-- Number of draws at support size r. -/
def draws (r : ℕ) := (3 * r + 1) / 2

theorem draws_eq (r : ℕ) : ⌈3 * (r : ℝ) / 2⌉₊ = draws r := by
  apply le_antisymm
  · apply Nat.ceil_le.mpr
    rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 2)]
    exact_mod_cast (show 3 * r ≤ draws r * 2 by unfold draws; omega)
  · have h := Nat.le_ceil (3 * (r : ℝ) / 2)
    rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 2)] at h
    have h' : 3 * r ≤ ⌈3 * (r : ℝ) / 2⌉₊ * 2 := by exact_mod_cast h
    unfold draws
    omega

/-- Occupancy for a uniform distribution on x categories, extended to real x ≥ 1. -/
def envelope (t : ℕ) (x : ℝ) := x * (1 - (1 - 1 / x) ^ t)

/-- Expected number of distinct indices. -/
def count {p : ℕ} (w : Fin p → ℝ) (t : ℕ) := ∑ i, (1 - (1 - w i) ^ t)

/-- Inverse concentration. -/
def effective {p : ℕ} (w : Fin p → ℝ) := 1 / ∑ i, (w i) ^ 2

/-- Either cap at the inverse concentration or retain the unmodified occupancy. -/
def width {p : ℕ} (w : Fin p → ℝ) (t : ℕ) (cap : Bool) : ℝ :=
  if cap then min (effective w) (count w t) else count w t

private theorem powerLower {p : ℕ} (hp : 47 ≤ p) :
    (99 / 100 : ℝ) ^ 155 ≤ (1 - 1 / (p : ℝ)) ^ draws p := by
  have hp' : (47 : ℝ) ≤ p := by exact_mod_cast hp
  have hp₀ : (0 : ℝ) < p := by linarith
  have h : (0 : ℝ) < p - 1 := by linarith
  have ht : 2 * (draws p : ℝ) ≤ 3 * p + 1 := by
    exact_mod_cast (show 2 * draws p ≤ 3 * p + 1 by unfold draws; omega)
  have hbase : Real.exp (-(1 / (p - 1 : ℝ))) ≤ 1 - 1 / (p : ℝ) := by
    rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos _)]
    calc
      1 = (1 - 1 / (p : ℝ)) * (1 / (p - 1) + 1) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (Real.add_one_le_exp _)
        (sub_nonneg.mpr ((div_le_iff₀ hp₀).2 (by linarith)))
  calc
    _ ≤ Real.exp (-(1 / 100)) ^ 155 := pow_le_pow_left₀ (by norm_num)
      (by linarith [Real.add_one_le_exp (-(1 / 100))]) _
    _ = Real.exp ((155 : ℕ) * (-(1 / 100) : ℝ)) := (Real.exp_nat_mul _ _).symm
    _ ≤ Real.exp ((draws p : ℝ) * (-(1 / (p - 1)))) := by
      apply Real.exp_le_exp.mpr
      norm_num
      field_simp
      linarith
    _ = _ := Real.exp_nat_mul _ _
    _ ≤ _ := pow_le_pow_left₀ (Real.exp_pos _).le hbase _

/-- The global bound includes the upward rounding in K. -/
theorem sharp {p : ℕ} (hp : 32 < p) : 37 * ⌈envelope (draws p) p⌉₊ ≤ 30 * p := by
  suffices h : ⌈envelope (draws p) p⌉₊ ≤ 30 * p / 37 by omega
  apply Nat.ceil_le.mpr
  by_cases hlarge : 47 ≤ p
  · have hf : 30 * (p : ℝ) ≤ 37 * ((30 * p / 37 : ℕ) : ℝ) + 36 := by
      exact_mod_cast (show 30 * p ≤ 37 * (30 * p / 37) + 36 by omega)
    have hp' : (47 : ℝ) ≤ p := by exact_mod_cast hlarge
    have hrat : 7 / 37 + 1 / 47 ≤ (99 / 100 : ℝ) ^ 155 := by norm_num
    have h := mul_le_mul_of_nonneg_left (hrat.trans (powerLower hlarge))
      (Nat.cast_nonneg (α := ℝ) p)
    unfold envelope
    linarith
  · interval_cases p <;> norm_num [draws, envelope]

theorem sharpAt37 : ⌈envelope (draws 37) 37⌉₊ = 30 := by
  apply (Nat.ceil_eq_iff (by decide : 30 ≠ 0)).mpr
  norm_num [draws, envelope]

variable {p : ℕ} (w : Fin p → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∑ i, w i = 1)

include hw hs

private theorem leOne (i : Fin p) : w i ≤ 1 :=
  (single_le_sum (f := w) (fun j _ ↦ hw j) (mem_univ i)).trans_eq hs

/-- Jensen's inequality with uniform weights, allowing zero masses. -/
theorem countUpper (hp : 0 < p) (t : ℕ) : count w t ≤ envelope t p := by
  have hp' : (0 : ℝ) < p := by exact_mod_cast hp
  have hu : ∑ _i : Fin p, (1 / (p : ℝ)) = 1 := by simp [hp'.ne']
  have hj := (convexOn_pow (𝕜 := ℝ) t).map_sum_le (p := fun i ↦ 1 - w i)
    (fun _ _ ↦ by positivity) hu (fun i _ ↦ sub_nonneg.mpr (leOne w hw hs i))
  simp only [smul_eq_mul, ← Finset.mul_sum, sum_sub_distrib, hs, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one] at hj
  rw [show (1 / (p : ℝ)) * (p - 1) = 1 - 1 / (p : ℝ) by field_simp] at hj
  unfold count envelope
  rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have h := mul_le_mul_of_nonneg_left hj hp'.le
  rw [← mul_assoc, mul_one_div_cancel hp'.ne', one_mul] at h
  linarith

theorem widthUpper (hp : 32 < p) {r : ℕ} (hr : r ≤ p) (cap : Bool) :
    ⌈width w (draws r) cap⌉₊ ≤ ⌈envelope (draws p) p⌉₊ := by
  apply Nat.ceil_le_ceil
  calc
    _ ≤ count w (draws r) := by cases cap <;> simp [width]
    _ ≤ count w (draws p) := by
      apply sum_le_sum
      intro i _
      exact sub_le_sub_left (pow_le_pow_of_le_one (sub_nonneg.mpr (leOne w hw hs i))
        (sub_le_self _ (hw i)) (by unfold draws; omega)) 1
    _ ≤ _ := countUpper w hw hs (by omega) _

omit hw hs in
/-- Both versions of the width rule attain the upper envelope at equal masses. -/
theorem uniformWidth (hp : 0 < p) (cap : Bool) :
    width (fun _ : Fin p ↦ 1 / (p : ℝ)) (draws p) cap = envelope (draws p) p := by
  have hp' : (1 : ℝ) ≤ p := by exact_mod_cast hp
  have hp₀ : (0 : ℝ) < p := by linarith
  have he : effective (fun _ : Fin p ↦ 1 / (p : ℝ)) = p := by
    simp only [effective, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hu : count (fun _ : Fin p ↦ 1 / (p : ℝ)) (draws p) = envelope (draws p) p := by
    simp only [count, envelope, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  unfold width
  rw [hu, he]
  have h : envelope (draws p) p ≤ p := by
    have hh : 0 ≤ 1 - 1 / (p : ℝ) :=
      sub_nonneg.mpr ((div_le_iff₀ hp₀).2 (by linarith))
    unfold envelope
    exact mul_le_of_le_one_right hp₀.le (sub_le_self _ (pow_nonneg hh _))
  simp [min_eq_right h]

/-- Full upper-bound statement for either branch, retaining any support size at most p. -/
theorem sharpWidth (hp : 32 < p) {r : ℕ} (hr : r ≤ p) (cap : Bool) :
    37 * ⌈width w (draws r) cap⌉₊ ≤ 30 * p :=
  (Nat.mul_le_mul_left 37 (widthUpper w hw hs hp hr cap)).trans (sharp hp)

private theorem concentrationBounds :
    1 ≤ ∑ i, (w i) ^ 2 * (p : ℝ) ∧ (∑ i, (w i) ^ 2) ≤ 1 := by
  constructor
  · have hh := sum_mul_sq_le_sq_mul_sq univ w (fun _ ↦ 1)
    rw [← sum_mul]
    simpa [hs] using hh
  · calc
      _ ≤ ∑ i, w i := sum_le_sum (fun i _ ↦ by
        rw [sq]; exact mul_le_of_le_one_right (hw i) (leOne w hw hs i))
      _ = _ := hs

theorem effectiveBounds : 1 ≤ effective w ∧ effective w ≤ p := by
  obtain ⟨h₁, h₂⟩ := concentrationBounds w hw hs
  rw [← sum_mul] at h₁
  have hpos : 0 < ∑ i, (w i) ^ 2 := by
    by_contra! h
    linarith [mul_nonpos_of_nonpos_of_nonneg h (Nat.cast_nonneg (α := ℝ) p)]
  unfold effective
  rw [le_div_iff₀ hpos, div_le_iff₀ hpos, one_mul, mul_comm (p : ℝ)]
  exact ⟨h₂, h₁⟩

omit hw hs in
private theorem identityCount (x : ℝ) (t : ℕ) :
    x * ∑ i ∈ range t, (1 - x) ^ i = 1 - (1 - x) ^ t := by
  have h := mul_geom_sum (1 - x) t
  rw [sub_right_comm, sub_self, zero_sub, neg_mul] at h
  linarith

/-- Jensen for each power in the geometric sum, with the masses as weights. -/
theorem countLower (t : ℕ) : envelope t (effective w) ≤ count w t := by
  have he := (effectiveBounds w hw hs).1
  have he₀ : 0 < effective w := by linarith
  have hinv : 1 / effective w = ∑ i, (w i) ^ 2 := by simp [effective]
  have hj (k : ℕ) : (1 - 1 / effective w) ^ k ≤ ∑ i, w i * (1 - w i) ^ k := by
    have hj := (convexOn_pow (𝕜 := ℝ) k).map_sum_le (p := fun i ↦ 1 - w i)
      (fun i _ ↦ hw i) hs (fun i _ ↦ sub_nonneg.mpr (leOne w hw hs i))
    simp only [smul_eq_mul, mul_sub, mul_one, sum_sub_distrib, hs, ← sq] at hj
    rw [hinv]
    exact hj
  unfold envelope count
  rw [← identityCount (1 / effective w), ← mul_assoc, mul_one_div_cancel he₀.ne', one_mul]
  apply (sum_le_sum (s := range t) (fun k _ ↦ hj k)).trans_eq
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [← mul_sum, identityCount]

/-- The lower exponential estimate uses T ≥ 3r/2 on the r support entries. -/
theorem bounds (hp : 0 < p) (cap : Bool) :
    (1 - Real.exp (-(3 / 2))) * effective w ≤ envelope (draws p) (effective w) ∧
    envelope (draws p) (effective w) ≤ width w (draws p) cap ∧
    width w (draws p) cap ≤ count w (draws p) ∧
    count w (draws p) ≤ envelope (draws p) p := by
  obtain ⟨he, he'⟩ := effectiveBounds w hw hs
  have he₀ : 0 < effective w := by linarith
  have he₁ : 0 ≤ 1 - 1 / effective w := sub_nonneg.mpr ((div_le_iff₀ he₀).2 (by linarith))
  have ht : 3 * (p : ℝ) ≤ 2 * draws p := by
    exact_mod_cast (show 3 * p ≤ 2 * draws p by unfold draws; omega)
  refine ⟨?_, ?_, ?_, countUpper w hw hs hp _⟩
  · unfold envelope
    rw [mul_comm]
    apply mul_le_mul_of_nonneg_left _ he₀.le
    apply sub_le_sub_left
    calc
      _ ≤ Real.exp (-(1 / effective w)) ^ draws p :=
        pow_le_pow_left₀ he₁ (by linarith [Real.add_one_le_exp (-(1 / effective w))]) _
      _ = Real.exp ((draws p : ℝ) * (-(1 / effective w))) := (Real.exp_nat_mul _ _).symm
      _ ≤ _ := Real.exp_le_exp.mpr (by field_simp; linarith)
  · have hu := countLower w hw hs (draws p)
    have h : envelope (draws p) (effective w) ≤ effective w :=
      mul_le_of_le_one_right he₀.le (sub_le_self _ (pow_nonneg he₁ _))
    cases cap <;> simp [width, hu, h]
  · cases cap <;> simp [width]


/-- Keep the zero masses in the indexing set but count only positive masses for T. -/
def active {n : ℕ} (a : Fin n → ℝ) : Finset (Fin n) := univ.filter fun i ↦ 0 < a i

private theorem activePos : 0 < (active w).card := by
  obtain ⟨i, _, hi⟩ := exists_ne_zero_of_sum_ne_zero (show ∑ j, w j ≠ 0 by rw [hs]; norm_num)
  exact card_pos.mpr ⟨i, mem_filter.mpr ⟨mem_univ _, (hw i).lt_of_ne hi.symm⟩⟩

/-- The full width inequality with r computed from the given weights. -/
theorem supportBounds (cap : Bool) :
    let r := (active w).card
    let t := draws r
    (1 - Real.exp (-(3 / 2))) * effective w ≤ envelope t (effective w) ∧
    envelope t (effective w) ≤ width w t cap ∧
    width w t cap ≤ count w t ∧
    count w t ≤ envelope t r := by
  let v : Fin (active w).card → ℝ := fun j ↦ w ((active w).equivFin.symm j).val
  have hsum (f : ℝ → ℝ) (hf : f 0 = 0) : ∑ j, f (v j) = ∑ i, f (w i) := by
    calc
      _ = ∑ i : ↥(active w), f (w i.val) :=
        (active w).equivFin.symm.sum_comp (fun i ↦ f (w i.val))
      _ = ∑ i ∈ active w, f (w i) :=
        ((active w).sum_subtype (p := fun i ↦ i ∈ active w) (fun _ ↦ Iff.rfl)
          (fun i ↦ f (w i))).symm
      _ = _ := by
        unfold active
        apply sum_filter_of_ne
        intro i _ hi
        exact (hw i).lt_of_ne (fun h ↦ hi ((congrArg f h.symm).trans hf))
  have hv : ∑ j, v j = 1 := (hsum id rfl).trans hs
  have he : effective v = effective w := by
    unfold effective
    rw [hsum (fun x ↦ x ^ 2) (by norm_num)]
  have hc (t : ℕ) : count v t = count w t := hsum (fun x ↦ 1 - (1 - x) ^ t) (by simp)
  have h := bounds v (fun _ ↦ hw _) hv (activePos w hw hs) cap
  simpa only [width, he, hc] using h

/-- Actual rounded width of the selector for p > 32. -/
def selected {n : ℕ} (a : Fin n → ℝ) (cap : Bool) : ℕ :=
  ⌈width a (draws (active a).card) cap⌉₊

/-- The implementation caps after rounding. In exact arithmetic the two orders agree,
and the rounded width is already between one and the number of positive weights. -/
theorem roundedRule (cap : Bool) :
    let r := (active w).card
    let u := count w (draws r)
    (selected w cap = if cap then min ⌈effective w⌉₊ ⌈u⌉₊ else ⌈u⌉₊) ∧
    1 ≤ selected w cap ∧ selected w cap ≤ r := by
  obtain ⟨h₁, h₂, h₃, h₄⟩ := supportBounds w hw hs cap
  refine ⟨?_, ?_, ?_⟩
  · cases cap
    · rfl
    · simp only [selected, width, ↓reduceIte]
      rcases le_total (effective w) (count w (draws (active w).card)) with h | h
      · rw [min_eq_left h, min_eq_left (Nat.ceil_le_ceil h)]
      · rw [min_eq_right h, min_eq_right (Nat.ceil_le_ceil h)]
  · have hpos := lt_of_lt_of_le
      (mul_pos (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by norm_num : -(3 / 2 : ℝ) < 0)))
        (lt_of_lt_of_le zero_lt_one (effectiveBounds w hw hs).1)) (h₁.trans h₂)
    exact Nat.ceil_pos.mpr hpos
  · have hr : 1 ≤ ((active w).card : ℝ) := by exact_mod_cast activePos w hw hs
    have hbase : 0 ≤ 1 - 1 / ((active w).card : ℝ) :=
      sub_nonneg.mpr ((div_le_iff₀ (by linarith)).2 (by linarith))
    apply Nat.ceil_le.mpr
    exact (h₃.trans h₄).trans (mul_le_of_le_one_right (by positivity)
      (sub_le_self _ (pow_nonneg hbase _)))

theorem selectedBounds (hp : 32 < p) (cap : Bool) :
    selected w cap ≤ ⌈envelope (draws p) p⌉₊ ∧ 37 * selected w cap ≤ 30 * p := by
  have hr : (active w).card ≤ p := by simpa using (active w).card_le_univ
  exact ⟨widthUpper w hw hs hp hr cap, sharpWidth w hw hs hp hr cap⟩

omit hw hs in
/-- A normalized witness attaining the maximum at every p > 32, for either cap policy. -/
theorem attainable (hp : 32 < p) (cap : Bool) :
    ∃ a : Fin p → ℝ, (∀ i, 0 ≤ a i) ∧ ∑ i, a i = 1 ∧
      selected a cap = ⌈envelope (draws p) p⌉₊ := by
  have hp' : 0 < p := by omega
  have hp₀ : (0 : ℝ) < p := by exact_mod_cast hp'
  refine ⟨fun _ ↦ 1 / (p : ℝ), fun _ ↦ by positivity, by simp [hp₀.ne'], ?_⟩
  have h : (active (fun _ : Fin p ↦ 1 / (p : ℝ))).card = p := by simp [active, hp₀]
  rw [selected, h, uniformWidth hp']

omit hw hs in
theorem attainedAt37 (cap : Bool) :
    ∃ a : Fin 37 → ℝ, (∀ i, 0 ≤ a i) ∧ ∑ i, a i = 1 ∧ selected a cap = 30 := by
  obtain ⟨a, ha, hs, h⟩ := attainable (p := 37) (by decide) cap
  exact ⟨a, ha, hs, h.trans (by simpa using sharpAt37)⟩

#print axioms draws_eq
#print axioms supportBounds
#print axioms roundedRule
#print axioms selectedBounds
#print axioms attainable
#print axioms attainedAt37

end
end Occupancy
