# The 0.02 endpoint misses smaller observational changes

Retrospective L5, draft. No Core predicate covers these recorded scores.

## Comparison

Does a zero recovery count at a loss threshold of 0.02 on observational
configurations imply that V16 never improves a score over the budget gate?
The records contain improvements and regressions. Only checked proposals
can differ. The script confirmed equal widths and scores elsewhere.

I joined 387 unique configuration keys to the paired records using cohort,
dataset, fold, seed, metric, task, dimensions and sample counts. All four
data hashes matched. The remaining 39 cases form a separate group. The five
rows named `null` are literal strings. The script checked V8, V15 and V16
scores and widths against the paired data for all 426 configurations.

W/T/L compares V16 against the budget-only ablation among checked proposals,
with absolute tie tolerance 1e-12. Widths counts configurations with changed
width. Added sums extra retained columns over configurations. Each threshold
cell gives gross recoveries / new losses relative to V8 from budget to V16.
A loss occurs when V8 score minus arm score reaches the threshold minus 1e-12.
Each score stays in its original metric units.

| Source | Checked / total | W/T/L | Widths | Added | 0.005 | 0.01 | 0.02 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observational | 49/243 | 13/28/8 | 24 | 2653 | 3/0 | 2/0 | 0/0 |
| Generated | 55/121 | 39/13/3 | 42 | 238 | 33/0 | 30/1 | 28/0 |
| Artificial challenge | 17/17 | 0/17/0 | 0 | 0 | 0/0 | 0/0 | 0/0 |
| Augmented | 3/6 | 0/3/0 | 0 | 0 | 0/0 | 0/0 | 0/0 |
| Additional | 6/39 | 4/2/0 | 4 | 440 | 0/0 | 0/0 | 0/0 |
| All | 130/426 | 56/63/11 | 70 | 3331 | 36/0 | 32/1 | 28/0 |

## Limits and opposing evidence

Among the 49 observational checks, budget already had zero losses of 0.02
against V8. There was no opportunity to recover one. At 0.005, losses fell
from four to one. Recoveries were ISOLET (96), Spambase (122) and Cornell
polarity (354). The last two also crossed 0.01. Cornell polarity contained
both the best and worst observational changes in balanced accuracy, +0.01502
(354) and -0.00750 (353), respectively. These are original case IDs.
I checked all three cutoffs for new losses. Generated case 8 crossed 0.01
in the adverse direction. All 28 recoveries at 0.02 came from generated data.

These configurations reuse data and are selected by a training gate. The
counts offer no population estimate. The ablation did not measure time.
`finding.json` includes case IDs and individual source breakdowns.

## Replay

Python 3.13.9 standard library, decimal comparisons, no sampling or seed.
Run from the LoopGT root.

```powershell
..\..\thesis-python.ps1 -B tmp/gt16/runs/20261215T184844Z-explorer-local-explorer-5460/scripts/check.py
```
