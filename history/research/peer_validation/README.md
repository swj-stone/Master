# Sampled single-peer, marginal ridge gains and exact duplicate columns

The validation compares the manuscript's selector with an independent marginal kernel run at either a supplied width or its own width, a variant using distinct nonconstant training columns, and model-based forward selection. Full, width-matched F, and seeded uniform selection are run through the same prediction pipeline. The original 405-configuration table and its clocks are retained under [fast_single](../fast_single/evidence-extension/summary.md).

## Runs

From `MastersThesis/history`, choose a fresh run directory. The two invocations below launch separate Python processes. Each process warms each distinct arm and times three repetitions per configuration on one numerical thread. Pass 2 reverses the method order. The loader checks the archived data, supports, scores and predictions where the corresponding historical arm exists.

```powershell
$runDir = 'results/minpi-study/peer-validation-replay'
.\thesis-python.ps1 -m research.peer_validation.benchmark $runDir --process 1
.\thesis-python.ps1 -m research.peer_validation.benchmark $runDir --process 2
.\thesis-python.ps1 -m research.peer_validation.benchmark $runDir --summarize --out "$runDir/tables"
.\thesis-python.ps1 -m research.peer_validation.report --evidence "$runDir/tables"
```

- [Paired results](evidence/paired.csv) give the widths, scores, support and prediction hashes, and both process medians for 405 main and 12 supplementary configurations.
- [Raw timings](evidence/raw-timings.csv.gz) record three measurements per process. `timed_arm` identifies the physical measurement when F or random selection was requested twice at the same width. [Protocol and hashes](evidence/protocol.json)
- [Direct comparisons](evidence/comparison.csv) give counts and time ratios by panel, input width, task, cohort and dataset name. A time ratio uses the larger of the two process-specific ratios, with the arm in `method` in the numerator. A score change smaller than or equal to `1e-12` in magnitude is a tie. Joint success requires fewer columns, shorter total time in both processes, and at most 0.02 loss on the task's primary score relative to Full. Mixed metrics have no pooled mean score difference.
- [Width components](evidence/width-components.csv) compare the variant with the existing score-only ablation using original peers and unadjusted width on 331 wide configurations. These rows have no component-specific clocks.

[Input-weighted results](evidence/input-weighting.csv) give equal weight to each of the 319 distinct main train--test input combinations. The [32-draw random reference](evidence/random-32.csv) keeps the sampled width on each of the 43 main configurations above 2,048 columns. It records test scores for independent random supports; it is a prediction-quality check without timing. Recreate it from this directory's project root with `./thesis-python.ps1 -m research.peer_validation.random_reference`.

## Three additional tasks

The [protocol fixed before evaluation](evidence-holdout/design.json) identifies the source files, checksums, split rules and seeds for Musk, Dry Bean and UJIIndoorLoc. The [paired table](evidence-holdout/paired.csv) contains the nine new configurations, with [direct comparisons](evidence-holdout/comparison.csv) and [raw timings](evidence-holdout/raw-timings.csv.gz). Reproduce from `MastersThesis/history`:

```powershell
.\thesis-python.ps1 -m research.peer_validation.external --prepare
.\thesis-python.ps1 -m research.peer_validation.external --process 1
.\thesis-python.ps1 -m research.peer_validation.external --process 2
.\thesis-python.ps1 -m research.peer_validation.external --summarize
```

## Algorithms

| Arm | Budget and computation |
|---|---|
| `fast` | The paper's sampled single-peer rule with its own width. |
| `marginal_fixed`, `marginal_own` | [Independent marginal kernel](marginal.py) using the same training rows as the paper. The former receives the paper's width before timing. The latter computes it from the marginal scores. Neither computes any feature--peer product. |
| `stable` | [Representative variant](stable.py). It checks exact equality on the full training design, excludes constant columns and evaluates one representative per distinct column. Row and peer budgets use the number of representatives. It uses raw scores to select width in both dimension regimes. Zero scores on every representative trigger retention of all original columns. |
| `greedy_rls` | [Independent Greedy RLS implementation](greedy.py) using the squared leave-one-out criterion on a fixed, train-standardized design. The penalty and bias parameter are both 1. All training rows are used. It receives the paper's width. We bounded the cost in advance by requiring `n × p² × c ≤ 8,000,000`, with one response for regression or binary classification and one per class otherwise. [Author's paper](https://staff.cs.utu.fi/~aatapa/publications/inpPaAiSa10b.full.pdf) · [Authors' reference implementation](https://github.com/aatapa/RLScore/blob/master/rlscore/learner/greedy_rls.py) |

The [boundary cases](boundaries.json) cover zero padding across the 32-column cutoff, exact duplicates, near duplicates and zero signals, plus a dense multi-output example of the correlation bound. Reproduce them with `./thesis-python.ps1 -m research.peer_validation.boundaries`. The [marginal tests](test_marginal.py) compare scores with the archived algorithm; the [Greedy RLS tests](test_greedy.py) compare every step of its selection path with explicit leave-one-out ridge refits.

The [correlation-dependent bound and replay instructions](lean/README.md) use the archived ridge panel definitions.
