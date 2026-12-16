module

public import LoopGT.Domains.SinglePeer.Claims.WidthShrinkage
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators
namespace LoopGT.SinglePeer.WidthShrinkage

private theorem pairBound (x y b : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (hb : 0 < b) :
    x^2 * (y^2/(y+b)) + (x^2/(x+b)) * y^2 ≤
      (x * (x^2/(x+b))) * y + x * (y * (y^2/(y+b))) := by
  have hxb : 0 < x+b := by positivity
  have hyb : 0 < y+b := by positivity
  field_simp
  nlinarith [mul_nonneg (mul_nonneg (mul_nonneg hx hy) hb.le) (sq_nonneg (x-y))]

/-- Shrinking a fixed nonnegative score vector by its permutation reference cannot
increase its effective width, including the upward rounding used by the selector. -/
public theorem widthShrinkage : Stmt_widthShrinkage := by
  intro n s b hs hb hs2 hw2
  let w := fun i => (s i)^2 / (s i+b)
  have hw (i) : 0 ≤ w i := div_nonneg (sq_nonneg _) (add_nonneg (hs i) hb.le)
  have hp (i j) : (s i)^2 * w j + w i * (s j)^2 ≤
      (s i * w i) * s j + s i * (s j * w j) := pairBound _ _ _ (hs i) (hs j) hb
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    Finset.sum_le_sum (s := Finset.univ) (fun j _ => hp i j))
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul] at hsum
  have cross : (∑ i, w i) * (∑ i, (s i)^2) ≤ (∑ i, s i) * (∑ i, s i * w i) := by
    linarith [hsum]
  have hsq := pow_le_pow_left₀ (mul_nonneg (Finset.sum_nonneg (fun i _ => hw i)) hs2.le) cross 2
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ s w
  have hprod := mul_le_mul_of_nonneg_left hcs (sq_nonneg (∑ i, s i))
  apply Nat.ceil_le_ceil
  apply (div_le_div_iff₀ hw2 hs2).2
  change (∑ i, w i)^2 * (∑ i, (s i)^2) ≤ (∑ i, s i)^2 * (∑ i, (w i)^2)
  apply le_of_mul_le_mul_right _ hs2
  calc (∑ i, w i)^2 * (∑ i, (s i)^2) * (∑ i, (s i)^2) =
         ((∑ i, w i) * (∑ i, (s i)^2))^2 := by ring
    _ ≤ ((∑ i, s i) * (∑ i, s i * w i))^2 := hsq
    _ = (∑ i, s i)^2 * (∑ i, s i * w i)^2 := by ring
    _ ≤ (∑ i, s i)^2 * ((∑ i, (s i)^2) * (∑ i, (w i)^2)) := hprod
    _ = ((∑ i, s i)^2 * (∑ i, (w i)^2)) * (∑ i, (s i)^2) := by ring

end LoopGT.SinglePeer.WidthShrinkage

