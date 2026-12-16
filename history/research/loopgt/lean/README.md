# Offline Lean proofs

The files under `LoopGT/Domains/` are a domain overlay for the existing LoopGT Lean package.
The local replay uses Lean 4.36.0 (compiler commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`)
and the Mathlib 4.36.0 release (commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`).
It uses the compiled dependencies and core module of a prepared LoopGT checkout.
Run this command from the directory containing this README, substituting that checkout's path.

```powershell
.\replay.ps1 -LoopGTRoot 'C:\path\to\LoopGT'
```

The script checks the toolchain pin and Mathlib manifest, compiles the overlay in a fresh
temporary directory, and checks the reported axioms of each target. The allowable standard
axioms are `propext`, `Classical.choice` and `Quot.sound`. The separate native LoopGT run
stages the overlay under its own package root for the domain audit.

## What the statements check

| Lean proof (in `LoopGT.SinglePeer`) | Mathematical scope |
|---|---|
| `familyNonempty` | Gives an explicit valid panel with one peer and one response coordinate. |
| `schurGain_proof` | Eq. (3). Constructs global minimizers for the peer-only and joint two-column ridge quadratic over any finite positive number of outputs. Their objective difference is the formula in the paper. |
| `peerBound_proof` | Eq. (5). Orthogonal peers have exactly the marginal gain and all eligible peer gains are nonnegative. Summing those terms gives the lower bound, and the minimum in Eq. (4) gives the upper bound. |
| `WidthShrinkage.widthShrinkage` | For a fixed vector of nonnegative scores, a strictly positive reference and positive effective-width denominators, the adjusted ceiling in Eq. (7) is at most its unadjusted counterpart. |

The nonemptiness witness comes from a four-row regression example with candidate
`z = (−1, 1, −1, 1)`, peer `k = (−1, −1, 1, 1)` and response `y = z`.
Each column has mean zero and population variance one. With both features included,
the candidate has one eligible peer. The columns have squared norm 4 and inner
product 0, so the paper's ridge penalty `√4 = 2` gives `A = diag(6, 6)` and
`B = (4, 0)ᵀ`. Substitution gives Schur curvature 6.

The first three targets use real-valued sufficient statistics for one candidate after peer
exclusion. Panel validity requires positive diagonal entries for the candidate and peers,
positive one-peer Schur curvatures and positive peer and output counts. The model takes
those conditions as inputs. The squared-response term in ridge loss cancels from each
objective difference. The width theorem compares weights calculated from the *same* scores.

The manuscript supplies the derivation connecting an input matrix and a positive ridge
penalty to the sufficient statistics. Row and peer sampling, the permutation expectation,
floating-point kernels, predictions and elapsed times are outside these Lean statements.
