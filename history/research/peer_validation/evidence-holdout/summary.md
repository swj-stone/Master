# Three additional UCI holdout tasks

The sampled single-peer rule removed columns and shortened the time from selection through prediction in both timing processes on all nine configurations. In eight, its test score was within 0.02 points of the full model or higher. At equal width its score exceeded uniform random selection in seven configurations and it ran faster in three. Against the marginal ridge ranking at the same width, it scored higher twice, tied five times and scored lower twice. These counts describe three tasks, each run with three seeds.

## Results by task

Each cell gives the median retained width, test score, and total milliseconds, in that order. For each configuration the displayed time averages the two process medians. Scores are balanced accuracy for the first two columns and held-out R² for the last. F and random selection use the sampled single-peer width unless a different width is specified.

| Method | Musk 2, 166 features | Dry Bean, 16 features | UJI longitude, 520 features |
|---|---:|---:|---:|
| Sampled single-peer | 75 / 0.8562 / 14.78 | 14 / 0.9090 / 12.80 | 122 / 0.8205 / 85.71 |
| Marginal ridge, same width | 75 / 0.7625 / 14.74 | 14 / 0.9090 / 13.27 | 122 / 0.8232 / 84.14 |
| Marginal ridge, own width | 73 / 0.7625 / 15.01 | 15 / 0.9110 / 14.37 | 122 / 0.8231 / 84.30 |
| Distinct-column variant | 80 / 0.7500 / 17.36 | 14 / 0.9090 / 13.07 | 126 / 0.8233 / 129.68 |
| F | 75 / 0.8438 / 22.86 | 14 / 0.9090 / 14.44 | 122 / 0.8223 / 142.47 |
| Random | 75 / 0.8438 / 14.54 | 14 / 0.9091 / 14.27 | 122 / 0.6907 / 72.80 |
| F at variant width | 80 / 0.8438 / 25.83 | 14 / 0.9090 / 14.44 | 126 / 0.8243 / 144.17 |
| Random at variant width | 80 / 0.7625 / 15.95 | 14 / 0.9091 / 14.27 | 126 / 0.7090 / 79.05 |
| Full | 166 / 0.8125 / 38.03 | 16 / 0.9078 / 16.64 | 520 / 0.7652 / 443.23 |

The differences below are paired within each configuration. The reported time ratio is the larger of the two process-specific ratios, with sampled single-peer in the numerator. A ratio below one means it ran faster in both processes. The score margin uses an absolute difference in the stated metric.

| Task | Seed | Columns kept | Score change from Full | Total time / Full |
|---|---:|---:|---:|---:|
| Musk 2 | 1129 | 75 | +0.0625 | 0.4442 |
| Musk 2 | 2027 | 55 | −0.0438 | 0.3388 |
| Musk 2 | 3469 | 75 | −0.0188 | 0.4425 |
| Dry Bean | 1129 | 14 | −0.0012 | 0.8364 |
| Dry Bean | 2027 | 14 | −0.0012 | 0.8222 |
| Dry Bean | 3469 | 14 | +0.0013 | 0.8252 |
| UJI longitude | 1129 | 119 | +0.0231 | 0.1995 |
| UJI longitude | 2027 | 123 | +0.0630 | 0.2000 |
| UJI longitude | 3469 | 122 | +0.0553 | 0.1992 |

On Musk, the rule improved upon the full model on one seed and lost 0.04375 on another. On Dry Bean the rule, F and the fixed-width marginal selector returned exactly the same 14 columns on each split. On UJI all three selection seeds improved upon Full and the sampled rule beat random by a median paired 0.1298 R². The fixed-width marginal selector tied the sampled rule on two UJI seeds and scored higher on the third. The data support a benefit from selecting a subset on this task but provide little evidence that peer corrections account for it.

## Inputs and measurement

- **Musk (Version 2).** All 6,598 conformations of the 102 molecules were retained. A stratified split put all conformations of each molecule on the same side, with 76 train and 26 test molecules. The ridge classifier fits conformation rows with molecule labels. Prediction pools decisions by molecule maximum and applies a zero threshold inside the timer. Balanced accuracy weighs molecules equally within each class. The 166 numeric measurements are predictors. Molecule and conformation identifiers are excluded. [UCI source](https://doi.org/10.24432/C51608)
- **Dry Bean.** All 13,611 rows and 16 measurements were retained. The 13,543 distinct predictor vectors included 68 duplicated pairs, each with a consistent label. The 75/25 split stratified the groups by their seven classes and preserved every pair within one side. Scoring used the held-out rows. [UCI source](https://doi.org/10.24432/C50S4B)
- **UJIIndoorLoc.** Each predictor was a signal measurement from one of 520 wireless access points. Undetected measurements, coded 100 by the data provider, were assigned −110 for this experiment. They comprised 96.54% of training values and 96.83% of validation values. The outcome was longitude. All seeds shared the official 19,937/1,111 split. Zero validation predictor vectors matched an entire training predictor vector. The three runs vary the selector seed on the same validation sample. [UCI source](https://doi.org/10.24432/C5MS59)

The task specifications and download checksums were recorded before measuring test scores. Two separate single-threaded Python processes each performed a warmup and three rotated timed repetitions per method. Timing includes selection, column slicing, preprocessing, ridge fitting, batch prediction and Musk pooling. Scoring follows prediction outside the timer. Each width-matched control receives its budget in advance. When the two requested control widths coincide, the paired file identifies the same underlying timing through `timed_arm` in the raw file. Greedy RLS exceeded the main experiment's predeclared work limit on each task. The original case registry already includes UCI Multiple Features, which was excluded from this panel.

The case, support, prediction and score checks passed in both independent processes. Nine configurations and nine arms give 81 rows in the paired file and 486 timing records. The process receipts, software hashes, input hashes and split details are included in the protocol. [Design](design.json) · [Paired results](paired.csv) · [Direct comparisons](comparison.csv) · [Raw timings](raw-timings.csv.gz) · [Protocol](protocol.json)

From `MastersThesis/history`, the four commands below reproduce the panel with the existing thesis interpreter. `--prepare` verifies or retrieves the three pinned UCI files. The optional `--base` argument selects a fresh local run directory for each repeat of the full study.

```powershell
.\thesis-python.ps1 -m research.peer_validation.external --prepare
.\thesis-python.ps1 -m research.peer_validation.external --process 1
.\thesis-python.ps1 -m research.peer_validation.external --process 2
.\thesis-python.ps1 -m research.peer_validation.external --summarize
```
