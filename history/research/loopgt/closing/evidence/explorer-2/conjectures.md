# Does changing the selected columns account for most additional successes?

L5 retrospective observation, draft. This finite audit concerns archived
measurements. No formal predicate for their causal attribution was specified.

For a strict saving threshold s, let D be the number of successes under V16
minus those under V8. Let C be the same difference on cases with different
selected-column hashes. The proposed explanation predicts 2C > D when D > 0.
A success requires k < p, raw loss to full at most 0.020000000001, and
100 times total milliseconds strictly below (100 − s) times the full-model
milliseconds in each of two passes.

| s | Cases | n | V16 | V8 | Gained | Lost | Net |
|---|---|---:|---:|---:|---:|---:|---:|
| 0% | Identical columns | 340 | 173 | 168 | 15 | 10 | 5 |
| 0% | Different columns | 86 | 65 | 64 | 1 | 0 | 1 |
| 0% | All | 426 | 238 | 232 | 16 | 10 | 6 |
| 0% | Marginal control | 343 | 175 | 169 | 16 | 10 | 6 |
| 10% | Identical columns | 340 | 121 | 121 | 8 | 8 | 0 |
| 10% | Different columns | 86 | 64 | 61 | 3 | 0 | 3 |
| 10% | All | 426 | 185 | 182 | 11 | 8 | 3 |
| 10% | Marginal control | 343 | 130 | 119 | 15 | 4 | 11 |

At 0%, only case 121 contributes to the positive net count among changed
selections. The proposed explanation fails here. At 10%, all three net
successes occur there. This is the strongest evidence for the explanation,
although even at 10% identical selections have 16 paired switches.

The marginal control compares marginal_v16 against marginal_fixed where
V16 and V8 use the same K. In these rows the column hashes match. Within
each matched-support comparison I checked width, prediction and decision
hashes, and score text. I found no disagreement. The control's largest
net difference was 11 at 10%. This shows sensitivity to timing. The
archive alone cannot separate timing variation from systematic overhead.

## Reproduction

From the thesis history directory, run the following command.

```powershell
.\thesis-python.ps1 tmp/gt16/runs/20261215T184740Z-explorer-local-explorer-6a4d/scripts/switches.py
```

Python 3.13.9, standard library only. No random draws. The original seeds
are matched per case. The script reads only notes/sources/v16/paired.csv
inside the LoopGT tree. It converts decimal strings to exact fractions.
The source SHA-256, switches and rational example records are in
[finding.json](finding.json). No certificate verification was performed.
