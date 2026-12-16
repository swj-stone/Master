# Setup Reviewer Report for `single_peer`

## Degenerate Instances

| Instance | Passage in Source that Rules It Out | Field of `Valid` that Excludes It |
|--------|----------------------------------|-----------------------------------|
| 0 players | "The peer set H contains all p columns" | `family.valid` |
| 0 features | "For p ≤ 32 the peer set H contains all p columns" | `family.valid` |
| A constant column | "mapping constant columns to zero" | `family.valid` |
| A peer set of size 0 | "For p ≥ 2, put H_j = H \ {j}" | `family.valid` |

## Definitions and Statements

| Source Reference | Verdict | Note |
|----------------|--------|------|
| `Panel.h`, `Panel.c`, `Panel.diag`, `Panel.peerDiag`, `Panel.cross`, `Panel.response`, `Panel.peerResponse` | ✅ | Matches the entries of the penalized Gram and feature–response matrices in §2.1 |
| `curvature` | ✅ | Matches Equation (3) in the paper, with the Schur complement |
| `residual` | ✅ | Matches the residual calculation in Equation (3) |
| `marginal` | ✅ | Matches Equation (2) in the paper, with the marginal gain in isolation |
| `gain` | ✅ | Matches Equation (3) in the paper, with the conditional gain with a peer |
| `score` | ✅ | Matches Equation (4) in the paper, with the minimum of marginal and peer average gain |
| `correlated` | ✅ | Matches Equation (5) in the paper, with the count of peers with nonzero cross-product |
| `family.valid` | ✅ | Requires `0 < h`, `0 < c`, `0 < diag`, `0 < peerDiag k`, and `curvature p k > 0` for all `k` |

## Checkers

| Condition | Forged Fixture that Fails It Alone |
|---------|-----------------------------------|
| `benchmark_counts` | None |

## Source Records

| Source | Read | Right |
|--------|------|-------|
| "Feature selection with sampled single-peer ridge gains" | full | right |

## Required Changes

1. [statement] Require the `family.valid` condition to explicitly state that `h > 0` and `c > 0` in the `valid` predicate.  
   Done when: The `family.valid` predicate in `Setup.lean` explicitly states `0 < h` and `0 < c` as required conditions.

2. [statement] Require the `family.valid` condition to explicitly state that `diag > 0` and `peerDiag k > 0` for all `k` in the peer set.  
   Done when: The `family.valid` predicate in `Setup.lean` explicitly states `0 < diag` and `0 < peerDiag k` for all `k`.

3. [statement] Require the `family.valid` condition to explicitly state that `curvature p k > 0` for all `k` in the peer set.  
   Done when: The `family.valid` predicate in `Setup.lean` explicitly states `curvature p k > 0` for all `k`.

4. [wording] Require the `score` function to explicitly state that it is the minimum of the marginal gain and the peer average gain, with the peer average gain being the mean of the conditional gains over the peer set.  
   Done when: The `score` function in `Statements.lean` explicitly states that it is the minimum of the marginal gain and the peer average gain, with the peer average gain being the mean of the conditional gains over the peer set.

5. [wording] Require the `correlated` function to explicitly state that it returns the set of peers with nonzero cross-product.  
   Done when: The `correlated` function in `Statements.lean` explicitly states that it returns the set of peers with nonzero cross-product.

## Suggestions

- [suggestion] Add a comment to the `score` function explaining that it is a concave function and that taking the minimum can introduce a downward bias.
- [suggestion] Add a comment to the `correlated` function explaining that it is used to determine which peers have a nonzero inner product with the candidate feature.

## Open Choices

- The paper does not specify whether the peer set is drawn from a fixed set of 8 columns or from a random subset of the features. The Setup assumes a fixed set of 8 columns. This choice is not made in the source.

## Doubts for a Human

- The paper does not specify the exact method for computing the cross-products and response statistics in the `Panel` structure. The Setup assumes a standard implementation, but this is not explicitly stated in the source.

## Verdict: REVISE

The Setup does not fully capture the source's formalisation. It lacks explicit conditions on the peer set size and the positivity of the curvature. The `score` and `correlated` functions are defined but lack explicit statements of their intended behavior. The peer set selection method is not clearly specified. These issues must be addressed before the Setup can be approved.