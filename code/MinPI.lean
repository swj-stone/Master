import Std

/-!
# Minimum updates on an ordered list of binary edges

A feature starts at +1. The first -1 edge determines the final value and its witness.
The state stores both pieces of information. The fourth-feature example below uses
integer hundredths of utility and integer bit masks, with feature 1 in the low bit.
-/

namespace MinPI

/-- A running minimum, including the first witness mask when it is negative. -/
inductive State where
  | positive
  | zero
  | negative (mask : Nat)
  deriving DecidableEq

/-- One scheduled pair. The successor is a thunk, so skipping it saves its evaluation. -/
structure Edge where
  mask : Nat
  before : Bool
  after : Unit → Bool

/-- Direct minimum, with ties resolved in favor of the earlier negative witness. -/
def dense (s : State) (e : Edge) : State :=
  match s, e.before, e.after () with
  | .negative m, _, _ => .negative m
  | _, true, false => .negative e.mask
  | .positive, false, true => .positive
  | _, _, _ => .zero

/-- Stop at a negative minimum. At zero, skip a successor of a losing predecessor. -/
def lazyStep (s : State) (e : Edge) : State :=
  match s with
  | .negative m => .negative m
  | .zero => if e.before then dense s e else .zero
  | .positive => dense s e

/-- The optimized update agrees for every possible binary game. -/
theorem update_eq (s : State) (e : Edge) : lazyStep s e = dense s e := by
  cases s <;> cases hb : e.before <;> cases ha : e.after () <;> simp [lazyStep, dense, hb, ha]

/-- All checkpoints have the same minimum and the same first witness, for any schedule. -/
theorem checkpoint_eq (es : List Edge) (k : Nat) :
    (es.take k).foldl lazyStep .positive = (es.take k).foldl dense .positive := by
  rw [show lazyStep = dense from funext fun s ↦ funext fun e ↦ update_eq s e]

/-- Utilities in hundredths from the four-feature example. -/
def u : Nat → Nat
  | 0 => 50
  | 1 => 75
  | 2 | 4 | 8 => 60
  | 6 => 81
  | 7 => 74
  | 14 | 15 => 80
  | _ => 65

/-- All downward crossings at 95 percent of 80, recorded as predecessor and added bit. -/
def crossings : List (Nat × Nat) :=
  (List.range 16).flatMap fun s ↦
    ([1, 2, 4, 8].filter fun i ↦ (s &&& i) == 0 && 76 ≤ u s && u (s ||| i) < 76).map
      fun i ↦ (s, i)

/-- Utility envelope over submasks at a given cardinality bound. -/
def envelope (r j : Nat) : Nat :=
  let eligible := (List.range 16).filter fun s ↦
    (s &&& r) == s && ([1, 2, 4, 8].filter fun b ↦ (s &&& b) != 0).length ≤ j
  (eligible.map u).foldl max 0

/-- Integral in units of 1/2000, omitting the common constant height of 0.1. -/
def integral (r : Nat) : Nat :=
  5 * ((List.range 4).map (envelope r)).sum + 2 * envelope r 4

/-- Removing feature 1 passes the full-utility check and loses 75/2000 of hypervolume. -/
theorem scalar_gate_counterexample :
    crossings = [(6, 1)] ∧ u 14 = u 15 ∧ integral 15 = integral 14 + 75 := by
  decide

#print axioms checkpoint_eq
#print axioms scalar_gate_counterexample
end MinPI
