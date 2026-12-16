# A conditional gain can vanish under group compression

L5, draft. This is a rational Explorer observation, without a LoopGT certificate
checker or human signoff. The current predicates for tail energy and the middle
window do not encode raw-column regression.

## Implication tested

For every fixed V16 partition with centered nonconstant response, does
zero combined conditional gain imply zero increase in unregularized OLS SSE
on dropping the raw tail columns? The following instance contradicts this
inference at the group stage.

Use the centered four-row columns and response in `finding.json`. Write
u = (-1,-1,1,1), v = (-1,1,-1,1), R = u, H = (u+v,2u+v), L = uv
(entrywise), and y = 7u - 9v. A and C use disjoint rows of identical values.
With the same training normalization in both factors the single-column
slopes are 7, -1, 1, 0. The high prediction equals u, so removing its
projection onto 7u leaves zero. The low prediction vanishes. Both omitted
directions have zero gain. For positive price and increasing savings, the
middle window is empty and full deletion has the highest utility.

Raw OLS can assign weights -25 and 16 to the two separate H columns and
recover y exactly. The core-only residual is -9v, orthogonal to the core.
The increase in raw SSE divided by centered response energy is 81/130.
The largest discrepancy observed is therefore 81/130 in one construction
at two sizes. To check whether scaling or the tiny block explains it, I
recomputed every slope and loss with 96 repeats per block, bringing each
block to 384 rows. The values persisted without rounding or a near-rank
cutoff. I did not search over all designs.

These results are compatible with both Lean statements. The partition is
given. Four features follow the upstream narrow path, so this does not
describe a full selector run or an observed change in a downstream score.

## Replay

Run from the LoopGT root. The wrapper runs the script from the history root.
Python 3.13.9 with standard library fractions, no random sampling or seed.

```powershell
..\..\thesis-python.ps1 -B tmp/gt16/runs/20261215T182508Z-explorer-local-explorer-5839/scripts/check.py
```
