# Source correspondence checklist

The author's development copy is the nine-page archived manuscript `history/paper/minpi-lowdim/main.pdf` (SHA-256 `c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11`). The author may use this checklist for human review. All boxes are open.

- [ ] Match `Panel.diag`, `peerDiag`, `cross`, `response` and `peerResponse` to the entries of the penalized Gram and feature–response matrices in §2.1.
- [ ] Check how actual sampled rows and standardization produce those statistics. The formal family assumes positive diagonals and Schur curvatures. Its target describes a nonempty eligible peer panel and at least one output coordinate. The paper's one-column fallback is a separate branch.
- [ ] Compare the minima of `pairLoss` in `Stmt_schurGain` with Eqs. (1) and (3). The omitted response-only constant cancels in the difference; both minima range over all real response-coordinate coefficients.
- [ ] Compare `score` and `correlated` with Eqs. (4) and (5). The candidate has already been excluded from its peer set. The correlation count tests an exactly nonzero cross-product.
- [ ] Review `Stmt_widthShrinkage` as a separate claim under its explicit fixed-vector, nonnegative, positive-denominator and positive-reference conditions. Compare these with the special all-zero and zero-reference branches and the supplied binary64 counterexample.
- [ ] Check the empirical table's identity, matched widths, score tolerance and both timing processes against §§3.2–4.3. Scores and measured durations remain observations with trust L5.
- [ ] Assess which results the model covers. The current targets establish no bound on downstream test loss or runtime and do not formalize the random-permutation expectation or Jensen argument.

