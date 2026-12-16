import CorrelationBound

open LoopGT.SinglePeer

namespace SinglePeerValidation

/-- A top-K set may use any tie-breaking rule at the Kth score. -/
def IsTopK {p : ℕ} (s : Fin p → ℝ) (K : ℕ) (T : Finset (Fin p)) : Prop :=
  T.card = K ∧ ∀ i ∈ T, ∀ j : Fin p, j ∉ T → s j ≤ s i

/-- If a member is omitted, equal cardinality forces selection of an outsider.
Strict separation rules out that exchange, including in the presence of ties elsewhere. -/
theorem mem_of_interval_gap {p K : ℕ} {s lo hi : Fin p → ℝ} {M T : Finset (Fin p)}
    (hM : M.card = K) (hT : IsTopK s K T) {j : Fin p} (hj : j ∈ M)
    (hlo : lo j ≤ s j) (hhi : ∀ i : Fin p, i ∉ M → s i ≤ hi i)
    (gap : ∀ i : Fin p, i ∉ M → hi i < lo j) : j ∈ T := by
  by_contra hn
  have hnot : ¬ T ⊆ M := by
    intro hsub
    have heq : T = M := Finset.eq_of_subset_of_card_le hsub (le_of_eq (hM.trans hT.1.symm))
    rw [heq] at hn
    exact hn hj
  obtain ⟨i, hiT, hiM⟩ := Finset.not_subset.mp hnot
  have hlt : s i < s j := ((hhi i hiM).trans_lt (gap i hiM)).trans_le hlo
  exact (not_lt_of_ge (hT.2 i hiT j hn)) hlt

/-- Specialization to the actual panel scores, correlation floors and marginal uppers. -/
theorem certified_mem {p K : ℕ} (panels : Fin p → Panel) (valid : ∀ i, family.valid (panels i))
    {M T : Finset (Fin p)} (hM : M.card = K) (hT : IsTopK (fun i ↦ score (panels i)) K T)
    {j : Fin p} (hj : j ∈ M)
    (gap : ∀ i : Fin p, i ∉ M → marginal (panels i) < panelFloor (panels j)) : j ∈ T :=
  mem_of_interval_gap (lo := fun i ↦ panelFloor (panels i)) (hi := fun i ↦ marginal (panels i))
    hM hT hj (panel_bounds _ (valid j)).2 (fun _ _ ↦ min_le_left _ _) gap

/-- Strict separation for each member certifies the entire reference set at this width. -/
theorem certified_eq {p K : ℕ} (panels : Fin p → Panel) (valid : ∀ i, family.valid (panels i))
    {M T : Finset (Fin p)} (hM : M.card = K) (hT : IsTopK (fun i ↦ score (panels i)) K T)
    (gap : ∀ j ∈ M, ∀ i : Fin p, i ∉ M → marginal (panels i) < panelFloor (panels j)) :
    M = T := by
  apply Finset.eq_of_subset_of_card_le ?_ (le_of_eq (hT.1.trans hM.symm))
  intro j hj
  exact certified_mem panels valid hM hT hj (gap j hj)

#print axioms mem_of_interval_gap
#print axioms certified_mem
#print axioms certified_eq

end SinglePeerValidation
