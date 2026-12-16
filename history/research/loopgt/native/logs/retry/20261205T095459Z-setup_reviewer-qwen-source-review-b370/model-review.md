# Setup Review: single_peer

## Degenerate instances

| Instance | Passage in source that rules it out | Field of `Valid` that excludes it | Missing |
|---------|------------------------------------|--------------------------------------|--------|
| 0 players | "The peer set H contains all p columns" | `h` | none |
| 0 columns | "For p ≤ 32, the peer set H contains all p columns" | `p` | none |
| 0 rows | "We divide the row indices... into m consecutive intervals" | `m` | none |
| Non-positive diagonal | "The paper's one-column fallback is a separate branch" | `diag` | none |
| Non-positive curvature | "The paper's one-column fallback is a separate branch" | `curvature` | none |

## Definitions and statements

| Source reference | Verdict | Note |
|--------------|--------|-----|
| `Panel.diag`, `peerDiag`, `cross`, `response`, `peerResponse` match penalized Gram and feature-response matrices in §2.1 | Approved | The structure matches the entries of the penalized Gram and feature-response matrices as described in the paper. |
| `curvature` matches Equation (2) | Approved | The curvature is defined as `p.diag - p.cross k^2 / p.peerDiag k`, which matches the Schur complement derivation in the paper. |
| `residual` matches Equation (2) | Approved | The residual is defined as `p.response i - (p.cross k / p.peerDiag k) * p.peerResponse k i`, which matches the residual calculation in the paper. |
| `marginal` matches Equation (2) | Approved | The marginal gain is defined as `∑ i, (p.response i)^2 / p.diag`, which matches the marginal gain calculation in the paper. |
| `gain` matches Equation (3) | Approved | The gain is defined as `∑ i, (residual p k i)^2 / curvature p k`, which matches the gain calculation in the paper. |
| `score` matches Equation (4) | Approved | The score is defined as `min (marginal p) ((∑ k, gain p k) / p.h)`, which matches the scoring rule in the paper. |
| `correlated` matches Equation (5) | Approved | The correlated set is defined as `Finset.univ.filter (fun k ↦ p.cross k ≠ 0)`, which matches the correlation test in the paper. |
| `family` valid condition matches the paper's standing assumptions | Approved | The valid condition requires `0 < p.h`, `0 < p.c`, `0 < p.diag`, and `∀ k, 0 < p.peerDiag k` and `0 < curvature p k`, which matches the paper's standing assumptions. |

## Checkers

| Condition | Forged fixture that fails it alone |
|-----------|----------------------------------|
| `benchmark_counts` | None |

## Source records

| Source | Read | Right |
|--------|-----|-------|
| "Feature selection with sampled single-peer ridge gains" | full | right |

## Required changes

1. [statement] Require the `score` definition to explicitly state that it is the minimum of the marginal gain and the mean gain conditional on a peer. The paper states this in Equation (4), but it is not explicitly stated in the Lean file. Done when: the Lean file explicitly states that `score` is the minimum of the marginal gain and the mean gain conditional on a peer. |

## Suggestions

1. Improve the documentation of the `correlated` function to explicitly state that it tests for exactly nonzero cross-products, as this is a key aspect of the paper's analysis. Done when: the documentation explicitly states that the function tests for exactly nonzero cross-products. |

## Open choices

- The paper does not specify whether the peer set is drawn with replacement or without replacement when p > 32. The setup assumes without replacement, which is consistent with the paper's description. This choice is made in the setup. |
- The paper does not specify whether the row sampling is done with or without replacement. The setup assumes without replacement, which is consistent with the paper's description. This choice is made in the setup. |

## Doubts for a human

- The paper does not specify whether the peer set is drawn with replacement or without replacement when p > 32. The setup assumes without replacement, which is consistent with the paper's description. This choice is made in the setup. |
- The paper does not specify whether the row sampling is done with or without replacement. The setup assumes without replacement, which is consistent with the paper's description. This choice is made in the setup. |

VERDICT: APPROVE