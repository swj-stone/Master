# Offline check of the sharp width bound

[SharpWidth.lean](SharpWidth.lean) formalizes the width inequalities in Proposition 1
of [the manuscript](../../../paper/minpi-lowdim/final/properties.tex) for normalized
nonnegative real weights. The argument starts at the weight vector. It assumes the
weights sum to one and counts their positive entries to obtain the support size
`r`. Setting `cap` to `false` uses the expected occupancy `U`. Setting it to
`true` uses `min(D₂, U)`.

## Replay

Run the following PowerShell command from `MastersThesis/history`.

```powershell
.\research\final_check\lean\replay.ps1
```

The default path is the existing local LoopGT checkout at `tmp/gt16`. On another
machine, use `-LoopGTRoot` to point to a prepared checkout with compiled Mathlib
and its dependencies under `.lake/packages`. Use `-Lean` to supply a path to
the compiler executable if it lives outside the default Windows elan directory.
The script checks the compiler version and package manifest, runs Lean with
warnings treated as errors, and verifies each axiom report. It restores
`LEAN_PATH` on exit. No download or build of external packages is required.

- Lean 4.36.0 at `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`
- Mathlib at `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`
- Permitted standard Lean axioms are `propext`, `Classical.choice` and `Quot.sound`.

## Theorems in the Occupancy namespace

| Theorem | Statement |
| --- | --- |
| `draws_eq` | Integer division of `3r + 1` by two gives the ceiling of `3r/2`. |
| `supportBounds` | For `T = draws r`, the bounds are `(1 − exp(−3/2))D₂ ≤ F_T(D₂) ≤ W ≤ U ≤ F_T(r)`. Zero weights are allowed. |
| `roundedRule` | Rounding each count before taking the minimum gives the same integer as rounding the minimum. The result lies between one and `r`. |
| `selectedBounds` | For `p > 32`, the rounded count obeys `K ≤ ⌈F_{T_p}(p)⌉` and `37K ≤ 30p`. |
| `attainable` | For each `p > 32`, uniform weights attain the upper envelope under either cap policy. |
| `attainedAt37` | At `p = 37` there are normalized weights for which `K = 30`. |

The proof of the global ratio uses a different numerical split from the manuscript.
Lean checks the cases from 33 to 46 by exact arithmetic. For larger dimensions it
uses `exp(x) ≥ 1 + x` and the rational bounds

$$
(1 - 1/p)^{T_p} \ge e^{-T_p/(p-1)}
\ge e^{-155/100} \ge (99/100)^{155} \ge 7/37 + 1/47 .
$$

This leaves enough slack to round the width up. The two Jensen bounds follow by
applying convexity of powers to the complementary masses. For the lower bound the
proof sums the resulting inequalities over the terms of a geometric series.

This check covers the exact real-valued width rule. It does not certify the mapping
from a data matrix to its weights, the floating-point implementation, the
residual exchange, predictive accuracy, or measured runtime.
