# A correlation-dependent bound for a sampled peer panel

The statements use the [archived `Panel` definition](../../loopgt/lean/LoopGT/Domains/SinglePeer/Setup.lean).
The inputs represent one candidate and its eligible peers through ridge Gram entries
and real-valued feature–response cross-products. A valid panel has at least one peer
and response coordinate, positive diagonal entries and positive Schur curvatures.

For a peer $k$, write $u=B_j/\sqrt{A_{jj}}$, $v_k=B_k/\sqrt{A_{kk}}$ and
$r_k=A_{jk}/\sqrt{A_{jj}A_{kk}}$. The standardized curvature is
$1-r_k^2>0$. The declarations in [CorrelationBound.lean](CorrelationBound.lean)
derive the exact conditional gain
$G_k=\lVert u-r_kv_k\rVert^2/(1-r_k^2)$ from the archived Schur formula.
The reverse triangle inequality gives

$$
L_k=\frac{(\lVert u\rVert-|r_k|\lVert v_k\rVert)^2}{1-r_k^2}\le G_k.
$$

Let $M=\lVert u\rVert^2$, $h$ be the panel size, and $d$ the number of peers
with nonzero cross-product. The last declaration proves

$$
(1-d/h)M \;\le\; \min\left(M,\frac{1}{h}\sum_k L_k\right)
\;\le\; \min\left(M,\frac{1}{h}\sum_k G_k\right).
$$

These inequalities concern selection-sample gains in exact real arithmetic.
The audited domain and the four archived LoopGT targets retain their previous definitions.

## Replay

From `MastersThesis/history`, use the existing local checkout with compiled dependencies:

```powershell
.\research\peer_validation\lean\replay.ps1 -LoopGTRoot tmp/gt-local
```

The script verifies the Lean and Mathlib pins, compiles the archived Setup source in a
temporary directory and checks all five declarations. Supply `-Receipt <path>` to save
the compiler version, source digests and per-declaration axiom output to a JSON file.
The [local replay receipt](receipt.json) records the verified inputs and axioms.

## Fixed-width membership

For a reference set $M$ with $|M|=K$, let $L_j$ be the correlation floor of
column $j$ and $U_i$ the marginal score of column $i$. If $j\in M$ and
$L_j>U_i$ for every $i\notin M$, every top-$K$ set of peer scores contains $j$.
Omitting $j$ would force the selection of an outside column with a strictly
lower score. If every member meets the condition, the two sets coincide.

[FixedKCertificate.lean](FixedKCertificate.lean) proves the finite-set argument
and instantiates its bounds from valid panels. Any ordering of tied scores is
admissible. Strict separation matters at the cutoff. Two equally scored columns
can each form a valid singleton. The empty and full reference sets coincide
with every top set of the same width by cardinality alone. This certificate
applies to the selection-sample ranking at the supplied width.

```powershell
.\research\peer_validation\lean\replay.ps1 -LoopGTRoot tmp/gt-local -FixedK -Receipt research/peer_validation/lean/fixed-k-receipt.json
```

The [fixed-width replay receipt](fixed-k-receipt.json) records the three new
declarations and identifies both the imported bound and the archived setup.
