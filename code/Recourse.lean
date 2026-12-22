import Std

/-!
# Minimum loss under deletion with replacement

Fix the observation, budget and any other eligibility constraints. Each entry in the list is
one eligible candidate. The predicate `hit` records whether a candidate uses a deleted feature.
The utility may be any natural number, including a binary success indicator. An empty list has
utility zero. All results allow ties, repeated candidates and nonmonotone utilities.
-/

namespace MinPI.Recourse

universe u

variable {α : Type u}

/-- Best attainable utility, including a fallback worth zero. -/
def peak (u : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => max (u x) (peak u xs)

/-- Smallest shortfall from a reference value, with full loss for an empty list. -/
def minGap (b : Nat) (u : α → Nat) : List α → Nat
  | [] => b
  | x :: xs => min (b - u x) (minGap b u xs)

/-- The minimum over replacement losses can be evaluated with a single maximum. -/
theorem minGap_eq (b : Nat) (u : α → Nat) (xs : List α) :
    minGap b u xs = b - peak u xs := by
  induction xs with
  | nil => simp [minGap, peak]
  | cons x xs ih =>
    rw [minGap, peak, ih]
    omega

/-- The candidates still available after deletion. -/
def survivors (hit : α → Bool) (xs : List α) : List α := xs.filter fun x ↦ !hit x

/-- Loss after choosing the best available replacement, relative to the original optimum. -/
def risk (u : α → Nat) (hit : α → Bool) (xs : List α) : Nat :=
  minGap (peak u xs) u (survivors hit xs)

theorem risk_eq (u : α → Nat) (hit : α → Bool) (xs : List α) :
    risk u hit xs = peak u xs - peak u (survivors hit xs) :=
  minGap_eq _ _ _

theorem peak_le_iff (u : α → Nat) (xs : List α) (b : Nat) :
    peak u xs ≤ b ↔ ∀ x ∈ xs, u x ≤ b := by
  induction xs with
  | nil => simp [peak]
  | cons x xs ih => simp [peak, Nat.max_le, ih]

theorem peak_survivors_le (u : α → Nat) (hit : α → Bool) (xs : List α) :
    peak u (survivors hit xs) ≤ peak u xs := by
  apply (peak_le_iff _ _ _).mpr
  intro x hx
  exact (peak_le_iff u xs _).mp (Nat.le_refl _) x (List.mem_filter.mp hx).1

/-- One step decomposes the original optimum exactly, even when no replacement remains. -/
theorem risk_add_peak (u : α → Nat) (hit : α → Bool) (xs : List α) :
    risk u hit xs + peak u (survivors hit xs) = peak u xs := by
  rw [risk, minGap_eq, Nat.sub_add_cancel (peak_survivors_le u hit xs)]

/-- Sum the conditional losses, recomputing the reference after every deletion. -/
def totalRisk (u : α → Nat) (xs : List α) : List (α → Bool) → Nat
  | [] => 0
  | hit :: rest => risk u hit xs + totalRisk u (survivors hit xs) rest

/-- Conditional losses telescope along any realized deletion path, including a greedy one. -/
theorem totalRisk_eq (u : α → Nat) (xs : List α) (path : List (α → Bool)) :
    totalRisk u xs path = risk u (fun x ↦ path.any fun hit ↦ hit x) xs := by
  induction path generalizing xs with
  | nil =>
    have h : survivors (fun x ↦ [].any fun f : α → Bool ↦ f x) xs = xs := by
      exact List.filter_eq_self.mpr fun _ _ ↦ rfl
    rw [totalRisk, risk_eq, h, Nat.sub_self]
  | cons hit rest ih =>
    let later := fun x ↦ rest.any fun f ↦ f x
    have h : survivors (fun x ↦ (hit :: rest).any fun f ↦ f x) xs =
        survivors later (survivors hit xs) := by
      simp [survivors, later, List.filter_filter, Bool.and_comm]
    rw [totalRisk, ih, risk_eq u (fun x ↦ (hit :: rest).any fun f ↦ f x), h]
    have ha := risk_add_peak u hit xs
    have hb := risk_add_peak u later (survivors hit xs)
    change risk u hit xs + risk u later (survivors hit xs) = _
    omega

/-- Binary utility of a candidate for a fixed success criterion. -/
def binary (win : α → Bool) (x : α) : Nat := (win x).toNat

theorem peak_binary (win : α → Bool) (xs : List α) :
    peak (binary win) xs = (xs.any win).toNat := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [peak, ih, List.any_cons, binary]
    cases win x <;> cases xs.any win <;> rfl

/-- The existence clause rules out vacuous hits when success was already impossible. -/
theorem risk_one_iff (win hit : α → Bool) (xs : List α) :
    risk (binary win) hit xs = 1 ↔
      (∃ x ∈ xs, win x = true) ∧ ∀ x ∈ xs, win x = true → hit x = true := by
  have loss (a b : Bool) : a.toNat - b.toNat = 1 ↔ a = true ∧ ¬b = true := by
    cases a <;> cases b <;> decide
  rw [risk, minGap_eq, peak_binary, peak_binary, loss, List.any_eq_true, List.any_eq_true]
  apply and_congr_right
  intro _
  constructor
  · intro h x hx hw
    cases hh : hit x with
    | true => rfl
    | false => exact False.elim (h ⟨x, by simp [survivors, hx, hh], hw⟩)
  · rintro h ⟨x, hx, hw⟩
    obtain ⟨hm, hs⟩ := List.mem_filter.mp hx
    simp [h x hm hw] at hs

/-- Binary risk is always zero or one, so failure of the hitting criterion gives zero. -/
theorem binary_risk_cases (win hit : α → Bool) (xs : List α) :
    risk (binary win) hit xs = 0 ∨ risk (binary win) hit xs = 1 := by
  unfold risk
  rw [minGap_eq, peak_binary, peak_binary]
  cases xs.any win <;> cases (survivors hit xs).any win <;> decide

/-! ## Budgeted pivotal deletions and inclusion-minimal blockers

Lists represent finite sets via membership. We require duplicate-free deletion lists whenever
their length represents a budget. The family of successful candidates is fixed across deletions.
-/

/-- At least one successful candidate avoids every deleted player. -/
def feasible (W : List (List α)) (D : List α) : Prop :=
  ∃ S ∈ W, ∀ x ∈ S, x ∉ D

/-- Removing fewer players cannot destroy a surviving successful candidate. -/
theorem feasible_antitone {W : List (List α)} {B D : List α} (h : B ⊆ D)
    (hd : feasible W D) : feasible W B := by
  obtain ⟨S, hs, ha⟩ := hd
  exact ⟨S, hs, fun x hx hb ↦ ha x hx (h hb)⟩

/-- A blocker destroys feasibility, but every proper subset restores it. -/
def minimalBlocker (W : List (List α)) (C : List α) : Prop :=
  ¬feasible W C ∧ ∀ B : List α, B ⊆ C → ¬C ⊆ B → feasible W B

/-- Every finite blocker contains an inclusion-minimal blocker. -/
theorem contains_minimalBlocker (W : List (List α)) (D : List α) (hd : ¬feasible W D) :
    ∃ C : List α, C.Sublist D ∧ minimalBlocker W C := by
  classical
  induction n : D.length using Nat.strongRecOn generalizing D with
  | ind n ih =>
    by_cases hs : ∃ B : List α, B ⊆ D ∧ ¬D ⊆ B ∧ ¬feasible W B
    · obtain ⟨B, hb, hstrict, hblock⟩ := hs
      let E := D.filter fun x ↦ decide (x ∈ B)
      have he : E.Sublist D := List.filter_sublist
      have hbe : B ⊆ E := by
        intro x hx
        exact List.mem_filter.mpr ⟨hb hx, decide_eq_true hx⟩
      have heb : E ⊆ B := by
        intro x hx
        exact of_decide_eq_true (List.mem_filter.mp hx).2
      have hlt : E.length < D.length := by
        apply Nat.lt_of_le_of_ne he.length_le
        intro heq
        exact hstrict ((he.eq_of_length heq) ▸ heb)
      have hne : ¬feasible W E := fun h ↦ hblock (feasible_antitone hbe h)
      obtain ⟨C, hc, hm⟩ := ih E.length (n ▸ hlt) E hne rfl
      exact ⟨C, hc.trans he, hm⟩
    · refine ⟨D, List.Sublist.refl _, hd, ?_⟩
      intro B hb hstrict
      exact Classical.byContradiction fun h ↦ hs ⟨B, hb, hstrict, h⟩

/-- A player can destroy feasibility after at most k prior deletions precisely when it belongs
to an inclusion-minimal blocker of size at most k + 1. No optimality of a greedy rule is needed. -/
theorem pivotal_iff_minimalBlocker (N : List α) (W : List (List α)) (i : α) (hi : i ∈ N)
    (k : Nat) :
    (∃ D : List α, D ⊆ N ∧ D.Nodup ∧ i ∉ D ∧ D.length ≤ k ∧
      feasible W D ∧ ¬feasible W (i :: D)) ↔
    (∃ C : List α, C ⊆ N ∧ C.Nodup ∧ i ∈ C ∧ C.length ≤ k + 1 ∧ minimalBlocker W C) := by
  classical
  constructor
  · rintro ⟨D, hd, hnd, hnot, hk, hf, hblock⟩
    obtain ⟨C, hc, hm⟩ := contains_minimalBlocker W (i :: D) hblock
    have hinc : i ∈ C := by
      apply Classical.byContradiction
      intro hmiss
      apply hm.1
      apply feasible_antitone _ hf
      intro x hx
      rcases List.mem_cons.mp (hc.subset hx) with hxi | hxd
      · exact False.elim (hmiss (hxi ▸ hx))
      · exact hxd
    have hsub : i :: D ⊆ N := List.cons_subset.mpr ⟨hi, hd⟩
    have hnodup : (i :: D).Nodup := List.nodup_cons.mpr ⟨hnot, hnd⟩
    exact ⟨C, hc.subset.trans hsub, hnodup.sublist hc, hinc,
      Nat.le_trans hc.length_le (Nat.succ_le_succ hk), hm⟩
  · rintro ⟨C, hc, hnd, hinc, hk, hblock, hmin⟩
    have hnot : i ∉ C.erase i := hnd.not_mem_erase
    refine ⟨C.erase i, List.erase_subset.trans hc, hnd.erase i, hnot, ?_, ?_, ?_⟩
    · rw [List.length_erase_of_mem hinc]
      omega
    · exact hmin _ List.erase_subset (fun h ↦ hnot (h hinc))
    · exact fun hf ↦ hblock (feasible_antitone (List.perm_cons_erase hinc).subset hf)

#print axioms minGap_eq
#print axioms risk_add_peak
#print axioms totalRisk_eq
#print axioms risk_one_iff
#print axioms binary_risk_cases
#print axioms contains_minimalBlocker
#print axioms pivotal_iff_minimalBlocker

end MinPI.Recourse
