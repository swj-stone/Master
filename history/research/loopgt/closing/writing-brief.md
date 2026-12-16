# Single-peer feature selection under a time budget

Working notes for the English manuscript, 15 December 2026. The manuscript still describes the original sampled rule. The version labels below identify experimental arms.

## What the evidence supports

A single-peer score measures how much a feature improves a ridge fit that already includes one other feature. Sampling limits the cost of evaluating these pairs. The empirical question is whether the resulting order of features improves prediction enough to justify its cost at a fixed width. A second question concerns the loss from deleting several low-ranked columns together.

Keep the original sampled rule as the reference method. Use the unadjusted residual-vote variant as the leading candidate under the original three criteria. It reuses cross-products to score features against residuals at a fixed width. Report the V8 refit as an accuracy comparator. Use V15 and V16 to study the risk of narrowing a selected set. The older width theorem assumes a fixed score vector. It cannot establish the quality of any of these rerankings.

## Suggested order of results

1. Present one paired comparison of the original rule, the residual vote, the independently sized marginal rule and the matched marginal, F and random controls. State which selector supplied each matched width. The matched controls receive that width without paying for its discovery. Use the independently sized marginal method for a deployable comparison.
2. Show the change in both score and elapsed time when the deletion budget changes. Separate the cost gate from the group calculation. Show performance by data source and report the two dominant timing contributors.
3. Explain why joint losses can be missed even with exact arithmetic. Put the following construction alongside the observed failures. The result is about the compressed estimator and does not require a statistical assumption about test data.
4. Include the stricter timing criterion, different timing schedules and alternative selection seeds as sensitivity analyses. Distinguish repeated measurements from independent replication.

## Two statements for the methods section

**Compressed projection.** Stack the centered response channels on the check rows into a vector \(y\) with positive squared norm. Write \(q_R,q_H,q_L\) for the successive orthogonal directions. Each is either a unit vector or zero when discarded. For \(P_q x=x-\langle x,q\rangle q\), set \(x=P_Ry\), \(z=P_Hx\), and \(u=P_Lz\). Then

\[
\frac{\|z\|^2-\|u\|^2}{\|y\|^2}=g_L,\qquad
\frac{\|x\|^2-\|u\|^2}{\|y\|^2}=g_H+g_L\leq 1,
\quad g_j=\frac{\langle y,q_j\rangle^2}{\|y\|^2}.
\]

Subtracting a unit projection lowers squared norm by the squared inner product. A discarded direction leaves the vector unchanged. Orthogonality preserves the inner products used in the later steps. The coefficients and residuals are computed on the same check rows. These identities quantify an in-sample fit with one scalar coefficient per group. [Statement](claims/TailEnergy.lean) and [proof](claims/TailEnergy/Proof.lean).

**When can the intermediate width win?** Hold the screening decision, proposed columns and gains fixed. For three distinct widths, let \(0<a<b\) be the modeled rewards for partial and complete deletion at the reference price. A multiplier \(t\ge 0\) gives utilities \(0,\ ta-g_L,\ tb-(g_H+g_L)\). Ties favor fewer deletions. The intermediate width wins exactly when

\[
       \frac{g_L}{a}<t\leq\frac{g_H}{b-a}.
\]

The left endpoint is open because keeping the complete set wins the first tie. The right endpoint is closed because partial deletion wins the second tie. Consequently a suitable price exists exactly when \(g_L(b-a)<g_H a\). For a single proposed deletion there are only two distinct widths. A failed gate or an undefined response gain bypasses this comparison. [Statement](claims/MiddleWindow.lean) and [proof](claims/MiddleWindow/Proof.lean).

The 130 evaluated configurations all had three distinct options. Of these, 58 had an empty price interval. The reference price selected the intermediate width in 23 configurations. On those 23 the intermediate option improved the score in eight, tied in three and lowered it in twelve compared with a choice restricted to both endpoints. The calculation uses recorded decimal gains. Quantization can change a comparison at a tie. [Intervals by configuration](evidence/price-windows.csv).

## A counterexample at a fixed proposal

Let \(u=(-1,-1,1,1)\) and \(v=(-1,1,-1,1)\). Repeat each four-row pattern 96 times in each of two disjoint samples. The three vectors \(u,v,u\odot v\) are centered, mutually orthogonal and have the same norm. For an integer \(m\ge1\), let the retained group contain \(u\), the stronger tail contain \(mu+v, 2mu+v\), and the weaker tail contain \(u\odot v\). Define

\[
y=\alpha u+\beta v,\qquad \alpha=(5m^2+2)/m,\qquad \beta=-6m^2-3.
\]

The four single-column slopes are \(\alpha,-1,1,0\). The two predictions in the stronger tail sum to \(mu\), already in the retained span. Both tail gains therefore vanish. Fitting the original columns separately recovers \(v\) from \(mu+v\) and \(u\). Deleting the tail increases the normalized least-squares residual by \(\beta^2/(\alpha^2+\beta^2)\). This fraction equals \(81/130\) at \(m=1\) and tends to one. No finite multiple of the compressed loss can upper-bound this original-column loss uniformly over such proposals. The example fixes a partition. Whether a particular proposal passes the earlier screens is a separate question. The downstream estimator in this construction is ordinary least squares. [Exact fractions and native kernel outputs](evidence/limits.json).

## Results paragraph for a draft

Across 426 configurations, narrowing the selected set with V15 caused 38 score drops of at least 0.02 relative to V8. A gate based on sample availability and estimated work reduced this count to 31. The group estimate reduced it to three. All 28 additional recoveries occurred on generated data. In the 243 configurations labeled observational, the gate alone had already removed all four large drops. No additional recovery was possible on that endpoint. The group estimate was evaluated in 49 of those 243 configurations.

Relative to the gate alone, group assessment improved the score in 13 of the 49 observational configurations and lowered it in eight. It retained 2,653 additional columns across 24 configurations. When the loss threshold was lowered to 0.01, the number of drops relative to V8 fell from two to zero. At 0.005 the count fell from four to one. These post hoc checks used the same predictions. The gate-only ablation was untimed. [Breakdown by source](evidence/explorer-3/conjectures.md).

Including selection, fitting and prediction, the sum of the paired times fell from 8.2475 seconds for V8 to 7.8777 seconds for V16. V16 was faster in both passes on 75 configurations and slower in both on 187. Excluding ISOLET and Gisette in a post hoc sensitivity analysis reversed the aggregate difference, from a saving of 369.73 milliseconds overall to an increase of 8.68 milliseconds on the remaining 411 configurations. A matched marginal ranking reached 240 joint successes compared with 238 for V16 and took 7.6117 seconds in aggregate.

V16 met the three criteria in six more configurations than V8. Five of the six net successes came from the 340 configurations on which both methods selected identical columns and made identical predictions. Requiring more than 10% time savings in both passes reduced the advantage to three configurations, all in the subset with changed selections. Two timing positions for the same marginal control yielded different classifications in 19 of 343 cases under that stricter rule. [Paired switches](evidence/explorer-2/conjectures.md).

## Checks before submission

- The test panel has been reused during development. The V16 reference price changed from \(1/\sqrt{384}\) to \(2/\sqrt{384}\) after exploratory training-side calculations. Identify the results as exploratory. The 21 additional configurations are part of this history.
- If a claim of general superiority is essential, fix the implementation and decision criteria before comparing on new real datasets. Report paired differences at the dataset level. Changing the selection seed on a fixed split tests a different source of variation.
- Keep AUC, balanced accuracy, \(R^2\) and grouped metrics separate. A score difference of 0.02 is an absolute change in the original units. The matched control can be quicker at the same width. The aggregate time is the sum of paired medians per configuration, distinct from wall time for the whole benchmark.
- The original manuscript's 405-row measurements belong to a different timing campaign. Keep their counts separate from the 426-row comparison. The local proofs are draft specifications pending independent source review. They supply no novelty claim or test-performance guarantee.
