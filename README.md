# Min-Marginal Power Indices for Multi-Objective Feature Selection

**Wenjie Shi and Chi Zhao** · Saint Petersburg State University

[Paper and appendix](paper/main.pdf) · [Algorithm](#algorithm) · [Results](#results) · [Repository guide](#repository-guide) · [Reproduce the results](#reproduce-the-results)

**MinPI** is a Python implementation of conditional min-marginal power indices for feature selection. It evaluates which feature groups a service can retire when both its feature budget and the mix of users it serves can change.

**If two feature groups form the best pair to remove, are they equally safe to name in advance?**

The first Breast Cancer rotation illustrates how an external withdrawal alters the risk of an early commitment.

> Under Linear, groups 7 and 8 form an optimal pair. If group 2 or 5 disappears, insisting on group 7 costs 0.452 more than choosing the best surviving partner, whereas group 8 attains the best partner risk for every withdrawal.

[Section 4.3](paper/regret-study.tex) · [Figure 2 — costs for all eight groups](paper/withdrawals.pdf) · Costs in $10^{-3}$ units.

| Validation decision | Group 7 | Group 8 |
| :--- | ---: | ---: |
| Initial cost | 0.000 | 0.000 |
| Worst cost after one withdrawal | 0.452 | **0.000** |

**Segment** selects a set of groups to remove together. **All** uses the conditional min-marginal power index to select one group before the other withdrawal is known. In this example, Segment selects the pair and All selects group 8.

<details>
<summary>From the paper’s abstract</summary>

> We introduce a conditional min-marginal power index that quantifies the worst-case minimax-regret cost of an early commitment across unknown cohort shares. We prove that optimal deletion pairs, binary threshold power indices, and Shapley or Banzhaf averages cannot identify the safest advance nominee, and establish a validation certificate that prunes outside candidates. An exact upper-envelope algorithm computes mixture regrets, conditional indices, and budget-specific model menus while decomposing deployment loss into attainable-performance loss and model-selection error.

[Full abstract](paper/abstract.tex)

</details>

## Algorithm

### Joint deletion across feature budgets

A service may offer several predictors, each with a different limit on the number of feature groups it can use. Removing a group affects every budget. For each subset $S$, the same fitted predictor receives a mean utility in each of two validation cohorts, $A_S$ and $D_S$. A single cohort share $t$ applies to every predictor.

```math
u_S(t)=(1-t)A_S+tD_S,\qquad 0\le t\le 1.
```

After deleting $B$, the service can use the best surviving subset at each budget $j$. The weighted sum measures the value of retaining this choice across budgets.

```math
F_B(j,t)=\max_{\substack{S\cap B=\varnothing\\ |S|\le j}} u_S(t),
\qquad \Phi_B(t)=\sum_{j=0}^{n} w_j F_B(j,t).
```

**Segment** minimizes the largest gap to a decision maker who learns the cohort share before choosing which $r$ groups to drop.

```math
R(B)=\max_{t\in[0,1]}\left[\max_{|C|=r}\Phi_C(t)-\Phi_B(t)\right],
\qquad B^\star\in\arg\min_{|B|=r}R(B).
```

The study uses $w_j=1/n$ for $j<n$ and $w_n=0.1$. With these weights, the dominated hypervolume of the size–loss frontier at $(1.1,1.1)$ is $0.11+\Phi_B(t)$. The constant cancels in regret comparisons.

**Why check interior shares?** In the [three-group example from Section 3](paper/solvers.tex), singleton utilities are $1-t$, $t$ and $0.8$. All other subsets score zero. Dropping the third group has zero regret at both endpoints, yet loses $0.3$ at every positive budget when $t=1/2$. Keeping the third group caps that loss at $0.2$.

### Choosing one group in advance

For two deletions, write $R_{ih}=R(\{i,h\})$, $m_h=\min_{i\ne h}R_{ih}$ and $R^\star=\min_h m_h$. If group $h$ disappears, a decision maker who waited can choose its best partner at risk $m_h$. A prior commitment to $i$ costs the difference.

```math
-P_i^{(0)}=m_i-R^\star,\qquad
C_i(R)=-P_i^{(1)}=\max_{h\ne i}(R_{ih}-m_h).
```

Each pair has its own worst cohort share. The subtraction compares the two worst risks. **Initial** draws uniformly from the set $I$ of groups in optimal validation pairs. **Restricted** minimizes $C_i(R)$ within $I$. **All** minimizes it over every group.

**When can the search stop?** Let $c_I$ be the lowest conditional cost inside $I$ and $g$ the lowest initial cost outside it. If $g\ge c_I$, a best nominee in $I$ is globally optimal. This certificate held in 30 of 55 Linear splits, 37 of 55 CART splits and 25 of 55 LightGBM splits.

<details>
<summary>Exact computation, the general index and the theoretical guarantees</summary>

1. **Trace the model switches.** For each deletion and budget, take the upper envelope of the surviving lines $u_S(t)$. Store the winning subset on each interval. These choices form the deployment menu.
2. **Evaluate regret.** Between consecutive switches of a deletion's own menu, its value is affine and the best competing value is convex. The gap attains a maximum at an interval endpoint. Theorem 3 gives at most $2m_B$ shares to check for a deletion with $m_B$ surviving subsets, including the two endpoints.
3. **Compute the conditional indices.** Start with $V(B)=-R(B)$ for every complete deletion. For a partial deletion $T$, work backwards over its possible completions.

```math
V(T)=\max_{i\notin T}V(T\cup\{i\}),\qquad
P_i^{(k)}=\min_{\substack{|T|=k\\ i\notin T}}
\left[V(T\cup\{i\})-V(T)\right].
```

Theorem 1 shows that the worst commitment cost $-P_i^{(k)}$ cannot decrease as the number of prior withdrawals grows. Proposition 1 gives monotone tables with identical optimal pairs, threshold profiles, Shapley values and Banzhaf values but different safest nominees.

For the 165 fitted benchmark panels, median computation took **2.004 ms** for the exact risks and **0.044 ms** for the conditional indices. These timings start after the $2^n$ subset scores are available.

[Algorithm 1](paper/solvers.tex) · [Conditional indices](paper/commitment.tex) · [Identification results](paper/identification.tex) · [Proofs](paper/proofs.tex) · [Timing study](paper/bounds.tex)

</details>

## Results

The benchmark covers **11 tasks** (nine classification and two regression), **five rotations**, **eight feature groups** and **256 subsets** per predictor and rotation. Linear uses penalized logistic regression for classification and ridge regression for continuous responses. CART uses a depth-four tree. LightGBM uses a shallow boosted ensemble.

The three families shared the same groups, sample splits and empty-set intercept predictions. In each of five rotations we used two folds for fitting, two for validation and one for testing. Variables were grouped by recursive correlation bisection on the fitting folds, and observations were split into two cohorts at the fitting median of the first principal component.

> We locked all pair deletions, advance nominations and model menus on the validation tables before evaluating test tables. At test time every rule used the same validation menu for a given deletion. We recorded the worst loss for each decision, averaged uniformly over ties, averaged the five rotations within each task and weighted the eleven tasks equally.

[Section 4.1](paper/regret-study.tex) · [Benchmark protocol](paper/design.tex) · [Figure 1 — paired differences and 95% intervals](paper/paired-risk.pdf)

All losses below are in **$10^{-3}$ units**. Lower is better. Intervals for benchmark differences use 50,000 paired bootstrap resamples of whole tasks.

### Joint deletion

When site counts or referrals reveal the cohort share after deletion, the validation menu specifies a model for each size limit. The locked loss $L$ compares this menu with the best attainable test performance at the same share, then takes the worst share. The switch points and models are fixed before testing.

> Segment reduced mean locked loss relative to threshold MinPI by 30% for Linear, 17% for CART and 29% for LightGBM (Table 1), achieving lower loss on every task in all three families.

| Joint rule · mean $L$ ↓ | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| **Segment** | 14.72 | **21.61** | 14.86 |
| Endpoints | 14.59 | 22.31 | 14.73 |
| Center | **13.04** | 22.23 | 14.97 |
| Box | 13.16 | 23.67 | **14.70** |
| Banzhaf | 15.40 | 23.42 | 14.91 |
| Robust Banzhaf | 15.17 | 24.75 | 15.04 |
| Shapley | 15.64 | 24.48 | 15.57 |
| Threshold MinPI | 21.03 | 26.07 | 20.87 |
| Minimum marginal | 17.33 | 27.49 | 16.25 |
| Singleton | 14.59 | **21.61** | 14.87 |
| Uniform | 22.21 | 31.43 | 23.61 |

[Table A2](paper/detail-joint.tex) reports medians, wins, ties, losses and intervals. **Threshold MinPI** ranks groups using a binary cutoff at 95% of the full model's validation utility. It tied all 28 pairs in 42, 19 and 38 of the 55 rotations for Linear, CART and LightGBM respectively.

<details>
<summary>How the comparison rules use the same scores</summary>

Segment minimizes the worst regret over the common share $t\in[0,1]$. Endpoints minimizes the larger of the two pure-cohort regrets and Center maximizes the midpoint value. Box minimizes the worst regret over the Cartesian product of the intervals joining each model's two cohort scores, permitting different effective shares across subsets.

For a group's contribution to a subset, Banzhaf averages over subsets, Shapley averages first within each size and then across sizes, and Minimum marginal takes the smallest contribution. Robust Banzhaf compares each pair's excess over the best pair separately in both cohorts. Singleton ranks groups by the Segment risk of deleting just that group. Uniform gives every pair equal probability.

[Decision rules in Appendix C](paper/design.tex) · [Implementation](experiment/algorithms/decision_rules.py)

</details>

**Where does the loss come from?** With Segment, selecting a model from the validation menu accounted for 81%, 90% and 79% of mean loss. The remaining cost came from losing access to the deleted groups. On Linear, Center had a higher deletion cost than Segment (2.90 vs. 2.73) but a lower model-choice cost (10.14 vs. 11.98), explaining its lower total. [Table A4](paper/parts.tex)

### Advance nomination

Apply the same worst-partner calculation to the held-out loss matrix $L$. The resulting $C_i(L)$ measures how much the early choice costs under the deployed menus. During selection, Mean averages the cost over possible withdrawals, while Center computes it at the midpoint of the two cohorts.

| Nomination rule · mean $C_i(L)$ ↓ | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| Initial | 10.41 | 16.05 | 9.27 |
| Restricted | 9.67 | 15.15 | 8.63 |
| **All** | 9.76 | 14.60 | **8.62** |
| Mean | 9.67 | **14.23** | 8.77 |
| Center | **9.48** | 15.81 | 9.29 |
| Banzhaf in $I$ | 9.79 | 14.50 | 8.83 |
| Banzhaf | 10.08 | 15.15 | 8.95 |
| Singleton | 9.62 | 16.04 | 9.21 |
| Uniform | 18.07 | 23.77 | 16.46 |

All reduced mean locked cost relative to Initial by **6%**, **9%** and **7%**. The paired 95% intervals for All minus Initial were $[-1.63,0.17]$, $[-3.42,0.53]$ and $[-1.35,-0.04]$. With test-time model reselection, the corresponding reductions in $C_i(R_v)$ were 39%, 61% and 20%. [Table 2](paper/rows-nomination.tex) · [Table A3](paper/detail-nomination.tex) · [Three withdrawals](paper/triple.tex)

<details>
<summary>Full models, greedy elimination and single-model attribution</summary>

The [full-model comparison](paper/tasks.tex) measures equal-share test **utility** in $10^{-3}$ units. Higher is better. The intercept scored 674.8 on average. Using all eight groups gave 871.5 for Linear, 807.8 for CART and 875.2 for LightGBM.

The [external baselines](paper/external-baselines.tex) compare decision losses under different fitting costs. Each cell gives **joint loss / nomination cost**. SBE fits 16 models for joint deletion and nine for nomination. Grouped permutation importance (PFI) and ShapG each use one fitted model.

| Method | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| Segment / All | 14.72 / 9.76 | **21.61 / 14.60** | **14.86 / 8.62** |
| Sequential backward elimination | 13.77 / 10.77 | 23.00 / 18.76 | 15.64 / 10.92 |
| Grouped PFI | **13.36 / 9.45** | 23.11 / 16.26 | 15.72 / 8.99 |
| ShapG without retraining | 16.89 / 14.22 | 25.81 / 17.35 | 17.60 / 11.83 |

PFI and ShapG use the same folds as the main study here, giving slightly different values from [Table A7](paper/external-baselines.tex).

</details>

### When a substitute disappears

The simulation pairs four signals with four proxies over 500 paired seeds. With independent proxies, Initial and All had similar linear-response costs (5.88 and 6.11). At correlation 0.95, the cost fell from **62.38** with Initial to **54.89** with Restricted and **50.59** with All. Under a nonlinear response at correlation 0.90, All reduced cost relative to Initial by 34% for CART and 29% for LightGBM.

[Figure 3 — proxy correlation and nomination cost](paper/substitution.pdf) · [Simulation design](paper/mechanisms.tex) · [Table A8](paper/simulation.tex)

## Repository guide

```mermaid
flowchart LR
    A["Fit all subsets"] --> B["Validation tables"]
    B --> C["Segment risks"]
    C --> D["Choose a pair"]
    C --> E["Score each nominee"]
    D --> F["Evaluate locked decisions"]
    E --> F
    A --> G["Held-out tables"]
    G --> F
```

| Location | What to look for |
| :--- | :--- |
| [`experiment/run.py`](experiment/run.py) · [`paths.py`](experiment/paths.py) | Command dispatch, worker settings, input paths and result packaging |
| [`experiment/algorithms/`](experiment/algorithms/) | [Segment solver](experiment/algorithms/segment_regret.py), [conditional indices](experiment/algorithms/conditional_indices.py), [nomination rules and menus](experiment/algorithms/decision_rules.py), [endpoint bounds](experiment/algorithms/endpoint_bounds.py) and [Box](experiment/algorithms/box_regret.py) |
| [`configs/`](configs/) · [`experiment/benchmarks/`](experiment/benchmarks/) | [Data acquisition](experiment/benchmarks/prepare_data.py), CSV paths and hashes, [cohort construction and model fitting](experiment/benchmarks/protocol.py), feature grouping and scoring |
| [`fit_subsets.py`](experiment/fit_subsets.py) · [`evaluate_rules.py`](experiment/evaluate_rules.py) | Build score tables, lock decisions on validation data and evaluate on held-out data |
| [`experiment/baselines/`](experiment/baselines/) · [`simulations.py`](experiment/simulations.py) | External comparisons and paired signal–proxy experiments |
| [`experiment/reports/`](experiment/reports/) · [`experiment/tests/`](experiment/tests/) | Diagnostics, table and figure generation, solver and workflow tests |
| [`paper/`](paper/) | [Manuscript](paper/main.tex), proofs, figures, table rows and references |
| `data/` · `result/` | Local datasets and generated results, both [ignored by Git](.gitignore) |

## Reproduce the results

Run the following commands in Bash or Git Bash with **Python 3.11 or later**. Use the same Python environment throughout. The final output is `result/experiment_results.zip`.

### 1. Get the MinPI branch and install dependencies

```bash
git clone --branch MinPI --single-branch --depth 1 https://github.com/swj-stone/Master.git MinPI
cd MinPI
python -m pip install -r requirements.txt
```

The [dependency file](requirements.txt) pins scikit-learn 1.9.0 for fold assignment, [ShapG 0.14.2](https://github.com/vectorsss/shapG/tree/v0.14.2) for the external comparisons and statsmodels 0.14.6 for its four data files.

<details>
<summary>Match the numerical environment used for verification</summary>

The Windows verification run used Python 3.13.9. To use the same numerical libraries with Python 3.13, install them alongside the project requirements.

```bash
python -m pip install -r requirements.txt numpy==2.4.6 scipy==1.18.0 pandas==3.0.3 scikit-learn==1.9.0 lightgbm==4.7.0 networkx==3.6.1
```

</details>

### 2. Prepare and verify the 14 candidate datasets

```bash
python -m experiment prepare-data
python -m experiment check
python -m pytest -q
```

The [data preparation command](experiment/benchmarks/prepare_data.py) retrieves missing snapshots and checks the SHA-256 digests of all ten local CSVs. Matching files are reused. For [Gisette](https://archive.ics.uci.edu/dataset/170/gisette), it reconstructs the [registered snapshot](configs/gisette.yaml) from the UCI training and validation files, including the original scaling and row order. If a checksum fails, inspect the file named in the error before replacing it. Confirm that `check` prints `Verified 14 datasets.` and resolve any external-baseline warning before starting the study.

| Source | Datasets | Location |
| :--- | :--- | :--- |
| scikit-learn | Breast Cancer, Diabetes, Digits, Wine | Loaded by the benchmark code |
| OpenML, UCI and the Abalone mirror | Abalone, Spambase, Madelon, Gisette, ISOLET, Credit Card Fraud | `data/raw/` |
| statsmodels | `anes96`, `fair`, `randhie`, `star98` | `data/statsmodels/datasets/<name>/<name>.csv` |

The main pool includes tasks with at least 350 observations and a full-model utility gain of at least 0.02 over the intercept for at least one predictor family. Wine and STAR98 fall below the size cutoff, and RAND HIE falls below the gain cutoff. This leaves the 11 tasks reported in [Table A1](paper/tasks.tex).

### 3. Run the study

```bash
python -m experiment all --workers 8
```

The [workflow](experiment/README.md) fits all subsets, freezes the validation decisions, evaluates held-out losses, runs both 500-seed simulations and the external baselines, then generates the tables, figures and results archive. [Threshold sensitivity](experiment/reports/quota.py) and the [alternative withdrawal reference](experiment/reports/cross_reference.py) are computed from the same scores and simulation draws.

> [!TIP]
> If a download is interrupted, repeat `prepare-data` to resume from the verified files. Rerunning `all` reuses validated subset scores. Use `--overwrite` to refit them. On Windows, if joblib reports a temporary-path encoding error, run `python -m experiment all --workers 1`. Keep the default fraud sampling ratio of four negatives per positive and the default inclusion cutoffs to reproduce the published task pool.

### 4. Read and verify the outputs

Check the archived rows against ten manuscript tables and the [same-fold reference for Table A7](experiment/tests/fixtures/external-baselines.tex) at the precision shown in the paper.

```bash
python -m experiment verify
```

The command reports missing or differing tables by name. To compare all eleven tables directly with the manuscript, use `python -m experiment verify --published`.

All paths below are relative to `result/`.

| Output | Paper result |
| :--- | :--- |
| `subset_scores/validation/` and `subset_scores/external/` | Separate score tables for each task and rotation |
| `rule_evaluation/health_check_tasks.csv` and `rule_evaluation/lock.json` | Main task pool and validation decisions |
| `rule_evaluation/exp1_upstream_summary.csv` | Joint deletion, Tables 1 and A2 |
| `rule_evaluation/exp2_nomination_r2_summary.csv` | Advance nomination, Tables 2 and A3 |
| `rule_evaluation/exp2_nomination_r2_contrasts.csv` | Paired differences and intervals for Figure 1b |
| `rule_evaluation/fig2_breast_cancer_profile.csv` | Initial and conditional costs in the opening example |
| `supplementary/quota_panels.csv` | Threshold sensitivity, Table A5 |
| `rule_evaluation/exp2_nomination_r3_summary.csv` | Three withdrawals, Table A6 |
| `simulations/simA_summary.csv` and `simulations/simB_summary.csv` | Linear and nonlinear substitutions, Table A8 |
| `supplementary/cross_reference_panels.csv` and `simulations/simA_reference_summary.csv` | Alternative withdrawal references, Table A9 |
| `baselines/external_baselines_perm_summary.csv` | SBE, PFI and ShapG comparisons, Table A7 |
| `diagnostics/` and `paper_assets/` | Diagnostic plots, figures and generated table rows |
| `experiment_results.zip` | Archive of the available study outputs |

To recover the two main comparisons, select the 11-task pool (`main`), covariate split (`pc`) and locked loss (`L`). Multiply the two raw means by 1,000 to match the paper.

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

folder = Path("result/rule_evaluation")

def main_loss(filename):
    rows = pd.read_csv(folder / filename)
    return rows.query("pool == 'main' and regime == 'pc' and metric == 'L'")

joint = main_loss("exp1_upstream_summary.csv")
nom = main_loss("exp2_nomination_r2_summary.csv")
scores = pd.DataFrame({
    "Segment": joint.query("rule == 'segment'").set_index("family")["mean"],
    "All": nom.set_index("family")["all"],
})
print((1000 * scores.loc[["linear", "cart", "lgbm"]]).round(2))
PY
```

The published means round to the following values. Small numerical differences can arise across library versions and hardware.

```text
        Segment    All
family
linear    14.72   9.76
cart      21.61  14.60
lgbm      14.86   8.62
```

<details>
<summary>Verify the opening example from the saved validation scores</summary>

The [index implementation](experiment/algorithms/conditional_indices.py) takes two arrays in subset-mask order. Bit zero represents group 1. The first row of `power` gives the initial indices and the second gives the indices after one withdrawal. Their negatives are costs.

```bash
python - <<'PY'
import json
from pathlib import Path
from experiment.algorithms.conditional_indices import assess

path = Path("result/subset_scores/validation/breast_cancer-0.json")
tables = json.loads(path.read_text(encoding="utf-8"))["families"]["linear"]["pc"]
out = assess(tables["first"], tables["second"], r=2)

def groups(mask):
    return [i + 1 for i in range(out["n"]) if mask & (1 << i)]

print([groups(mask) for mask in out["selected"]])
for group in (7, 8):
    costs = [round(max(0.0, -stage[group - 1]) * 1000, 3) for stage in out["power"]]
    print(group, costs)
PY
```

```text
[[7, 8]]
7 [0.0, 0.452]
8 [0.0, 0.0]
```

</details>
