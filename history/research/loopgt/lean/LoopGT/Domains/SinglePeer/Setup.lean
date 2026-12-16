module

public import LoopGT.Core
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! One candidate of the paper, after row sampling, standardization and exclusion of the
candidate from its own peer set. The inputs are its ridge sufficient statistics. -/

@[expose] public noncomputable section

namespace LoopGT.SinglePeer

structure Panel where
  h : ℕ
  c : ℕ
  diag : ℝ
  peerDiag : Fin h → ℝ
  cross : Fin h → ℝ
  response : Fin c → ℝ
  peerResponse : Fin h → Fin c → ℝ

def curvature (p : Panel) (k : Fin p.h) : ℝ :=
  p.diag - p.cross k ^ 2 / p.peerDiag k

def residual (p : Panel) (k : Fin p.h) (i : Fin p.c) : ℝ :=
  p.response i - (p.cross k / p.peerDiag k) * p.peerResponse k i

def marginal (p : Panel) : ℝ := (∑ i, (p.response i) ^ 2) / p.diag

def gain (p : Panel) (k : Fin p.h) : ℝ := (∑ i, (residual p k i) ^ 2) / curvature p k

def score (p : Panel) : ℝ := min (marginal p) ((∑ k, gain p k) / p.h)

def correlated (p : Panel) : Finset (Fin p.h) :=
  Finset.univ.filter (fun k ↦ p.cross k ≠ 0)

def family : LoopGT.Family where
  Inst := Panel
  valid p := 0 < p.h ∧ 0 < p.c ∧ 0 < p.diag ∧ ∀ k, 0 < p.peerDiag k ∧ 0 < curvature p k

/-- Two-column ridge objective for one output, with the response-only constant omitted. -/
def pairLoss (p : Panel) (k : Fin p.h) (i : Fin p.c) (u v : ℝ) : ℝ :=
  p.diag * u^2 + 2 * p.cross k * u * v + p.peerDiag k * v^2 -
    2 * (p.response i * u + p.peerResponse k i * v)

end LoopGT.SinglePeer
