# Choosing the number of features from single-peer ridge gains

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Individual results](results.csv) · [Subgroup comparisons](comparisons.csv) · [Numerical checks](diagnostics.csv) · [Timing replicates](timings.csv.gz) · [Resampling](resampling.csv)

The manuscript presents one procedure. The production entry point is `research.final_check.selector.chosen` in the thesis checkout. The companion replication archive includes the native code, 67 configurations that can be fitted offline and a Lean 4.36.0 check of Proposition 1. The Lean proof begins with normalized weights and exact arithmetic. The remaining mathematical arguments appear in the paper.

## Contents

- `study=development` comprises the 426 configurations used during algorithm development. `study=additional` comprises another 24 configurations evaluated after fixing the code. Case numbers are local to each panel. Use study, case ID and arm to identify a result. Read CSV files with `keep_default_na=False` in pandas to preserve the dataset label `null`.
- To count a repeated split once, sort by case ID within each panel and keep the first occurrence of each tuple of the four input hashes. Of the 332 distinct development inputs, the peer, independently sized marginal, matched marginal, F and random filters passed in 196, 190, 207, 112 and 116. The corresponding counts on the 20 distinct additional inputs were 8, 8, 10, 4 and 8. These are descriptive checks. Distinct inputs can still share rows or source data.
- The six arm identifiers are `peer` (Single-peer), `automatic` (independently sized marginal), `matched` (width-matched marginal), `F_fixed`, `random_fixed` and `full`. The matched marginal, F and random controls receive the value of K for free. The clocks retain their original positions in a seven-method schedule. The companion archive preserves the seventh arm, `previous`, an internal comparison with an earlier calculation based on the inverse sum of squared weights. It also differs in numerical tie handling. It achieved 249/426 and 11/24 joint successes, compared with 250/426 and 11/24 for the final procedure. This comparison does not isolate the change in the width formula.
- `p` and `k` count input and retained columns. `score` is a higher-is-better test score. `loss` equals full score minus selected score, in the original units. Each timing column is in milliseconds. Suffixes 1 and 2 identify the process medians and unsuffixed times average the two medians. Selection is included in total time. The full model constructs its column index inside the timer.
- `safe` means a strict reduction with a loss no greater than 0.02, allowing 1e-12 for numerical comparisons. `fast` requires less time than Full in both processes. `joint` requires both. `strict` also requires more than 10 percent time saved in each process. In comparisons, wins, losses, gains, paired time ratios and direction counts refer to Single-peer relative to the named comparator. Method totals and counts refer to the named method.
- `diagnostics.csv` compares the production calculation with explicit matrix arithmetic on the same sampled rows. The low and high draw multipliers are diagnostics on the development panel only. Empty fields indicate inapplicable measurements. `resampling.csv` gives means and percentile ranges across dataset labels on that panel.
- `figures.py` uses only `results.csv`. The four figures are vector PDFs. Figure 4 contrasts the measured losses on the two simulations with the theoretical gap for the diffuse design. The standalone verification script checks row counts, medians, paired input digests, width matching, scores and success flags. The exported records omit the raw training and test data. The manuscript source package can be typeset without rerunning the benchmark.
- `simulations.py` reconstructs the 64 controlled simulations and checks all 256 input hashes. The hash check uses the numerical environment in the manuscript, including a single numerical thread. Other BLAS builds or CPU instructions may give slightly different floating-point dot products. The script also evaluates the two population formulas independently of the test predictions.
- Use `SHA256SUMS.txt` to verify the supplied files before regenerating them. The archive includes scripts for verification, simulations and plots. Rerunning all 450 configurations also requires the thesis checkout and the original data archives.

## Rebuild

Run XeLaTeX three times on `main.tex` in this directory. The manuscript archive supports the following commands from the directory containing this file. Run Python with assertions enabled. If you extracted the larger replication archive, its root README also describes the native build, offline model fits and regeneration of the tables.

```sh
python verify.py
python simulations.py
python figures.py
```

In the full thesis checkout, see `research/final_check/README.md` for the inputs, native build and timing protocol. The repository command `.\thesis-python.ps1 paper/minpi-lowdim/final/export.py` regenerates the tables and data extracts from those archives before running the scripts above. The paper archive includes source tables, figures and measurement extracts. It requires no network access for typesetting.
