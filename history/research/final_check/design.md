# Decision record for the manuscript

The development panel contains 426 configurations already seen in earlier research. We compared the unadjusted residual vote, the strongest archived method under the original three-way count, with one revision to the width rule. Pilot comparisons on the historical main panel considered conjugate-gradient reranking and occupancy-based widths. Pilot timing was not used as evidence. The revision uses expected distinct selections, a budget of one and a half draws per supported feature rounded up, and a cap at the collision-based count when the centered design cannot have full column rank. The chosen constants reflect exploratory development.

## Selection criteria

Use the same seven-arm measurement for the decision. Count only strict column reductions, measure score differences in the original units, and require faster selection through prediction in each of two timing passes. Keep the original loss threshold of 0.02 for reporting and examine time savings above 10 percent separately. Prefer the revision if it improves the number of reductions within the score tolerance and decreases cumulative time vs the incumbent, provided that the three-way count does not materially deteriorate. Inspect the distribution of changes, the total column count, and the matched and independently sized marginal controls before selecting the primary method. The accumulated time is strongly influenced by ISOLET. Repeat the comparison without this source. No claim of uniform superiority follows from a higher count.

Freeze the choice on development results before running a separate panel. Use all eligible additional tasks, retain every unfavorable outcome, and do not retune from this check. The article will present one selector. The internal incumbent and pilot alternatives remain in the research record only.

The production entry point for the new candidate is `selector.chosen`. The exploratory arguments of `select` allow reproduction of the width pilot. `select_unadjusted` is the incumbent. The independent evaluation compares fixed algorithms without using test labels for ranking or width.
