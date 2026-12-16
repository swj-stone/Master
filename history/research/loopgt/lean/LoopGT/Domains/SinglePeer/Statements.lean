module

public import LoopGT.Domains.SinglePeer.Setup

@[expose] public noncomputable section

namespace LoopGT.SinglePeer

def Stmt_nonempty : Prop := LoopGT.Witness family (fun _ ↦ True)

/-- Equation (5), with d the number of eligible peers having nonzero cross-product. -/
def Stmt_peerBound : Prop :=
  LoopGT.Witness family (fun _ ↦ True) ∧
    LoopGT.Holds family (fun _ ↦ True) (fun p ↦
      (1 - ((correlated p).card : ℝ) / p.h) * marginal p ≤ score p ∧ score p ≤ marginal p)

/-- The best joint fit lowers the peer-only minimum by the gain in Eq. (3).
The two inequalities establish global minima over all real coefficient vectors. -/
def Stmt_schurGain : Prop :=
  LoopGT.Witness family (fun _ ↦ True) ∧
    LoopGT.Holds family (fun _ ↦ True) (fun p ↦ ∀ k : Fin p.h,
      ∃ (v₀ u₁ v₁ : Fin p.c → ℝ),
        (∀ v : Fin p.c → ℝ, (∑ i, pairLoss p k i 0 (v₀ i)) ≤
          ∑ i, pairLoss p k i 0 (v i)) ∧
        (∀ u v : Fin p.c → ℝ, (∑ i, pairLoss p k i (u₁ i) (v₁ i)) ≤
          ∑ i, pairLoss p k i (u i) (v i)) ∧
        (∑ i, pairLoss p k i 0 (v₀ i)) - (∑ i, pairLoss p k i (u₁ i) (v₁ i)) =
          gain p k)

end LoopGT.SinglePeer
