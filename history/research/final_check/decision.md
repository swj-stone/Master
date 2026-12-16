# Selection before the additional evaluation

Freeze the production entry point `research.final_check.selector.chosen` from the development protocol, SHA-256 of vote.c a09a970e28850720aff6644f1600936749dd05098f203cbcf37787659acc43d6 and of selector.py b8766029f9408a6d6d1c8fb21a237edd1efff0872cfb991d9e42b8a12e9782da.

On the development grid the counts for reductions within tolerance, joint and strict joint are 299, 256 and 189 against 292, 243 and 188 for the incumbent. Summed case times decrease from 8030 to 7484 ms. This meets the development decision in design.md. Limitations are a rise in the median retained fraction from 43.57 to 50 percent, a small rise in the sum of selected columns from 117123 to 118291, a rise in median paired time of 1.77 percent and no aggregate time advantage on dropping ISOLET. The independently sized marginal control has 244 joint cases. The conditional marginal control given the width without charge has 260 joint cases. Use the frozen selector as the single method in the paper. Do not claim that it dominates other methods or retune it against the additional tasks.

The explicit NumPy reconstruction gives exactly the same widths in all 349 wide cases, with some differing memberships. Assess their proximity to the cutoff and the effect on test scores separately. These are diagnostic reconstructions only.

## Numerical amendment before any supplementary task was evaluated

In 42 development cases, a discrepancy of at most 4.32e-14 relative in the votes at the cutoff changed membership and resulted in a maximum score discrepancy of 0.04413. This is material under a 0.02 tolerance. Freeze the same mathematical width and residual algorithms with initial wide ranks rounded to 30 significant binary bits after computing the width. Keep a copy of the pre-amendment kernel in development. Run the complete grid again. Use the amendment if cross-implementation support agreement improves and the algorithm still satisfies the original development decision. No selection by supplementary scores.

## Final disposition

Retain the rounded implementation in the manuscript. Native vote kernel SHA-256 is 50a17cd1326c70d7f7c6b9d1820651fc8ab159804d041ecc24eb41ac4ba058d4. The Python entry point and benchmark driver match the first protocol. The mathematical method and all 426 selected widths stayed fixed. The separate reconstruction matched 349 of 349 wide sets on development and 18 of 18 on the additional tasks. No additional example was used to revise the procedure.

| Development method | Reduced | Within 0.02 | Joint | Strict joint | Sum of times (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-peer, rounded | 426 | 299 | 250 | 188 | 7.912 |
| Internal incumbent | 424 | 292 | 249 | 182 | 8.586 |
| Independently sized marginal | 423 | 292 | 237 | 183 | 8.549 |
| Matched marginal | 426 | 290 | 258 | 199 | 7.700 |

Compared with the incumbent, 138 scores increased, 190 tied and 98 decreased. The paired median time increased 2.68 percent, although summed time decreased 7.85 percent. Dropping ISOLET reversed the summed comparison (3.754 vs 3.593 s). Among 54 cases with at least 5000 training rows, joint counts fell from 48 to 45 while strict joint counts rose from 35 to 44. At more than 2048 columns the joint count fell from 25 to 22. The original selection criteria favor this candidate. The one-case joint difference alone is weak evidence, and other timing schedules may reverse it.

The additional panel has 11 joint successes for each of the selected method and the incumbent. The independently sized marginal filter has 10 and the width-matched marginal filter has 13. No comparison establishes universal superiority. The alternative draw rates were untimed diagnostics. The higher multiplier recovered six more cases within tolerance on the wide development data and increased median K from 72 to 79. It was not evaluated on the supplementary panel.

The article presents the selected method and five controls. Version archives, exploratory runs and the development-only comparison remain here to document the choice. The PDF and source are under paper/minpi-lowdim/final.
