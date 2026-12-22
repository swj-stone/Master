# Min-Marginal Power Indices for Multi-Objective Feature Selection

**Wenjie Shi and Chi Zhao** · Saint Petersburg State University

[How it works](#how-it-works) · [Results](#results) · [Repository guide](#repository-guide) · [Reproduce the results](#reproduce-the-results)

**MinPI** helps you decide which feature groups to remove. You can choose two groups together or commit to one before you know which other group will become unavailable.

On the first Breast Cancer split, the linear model favored dropping **groups 7 and 8** together. But if group 2 or 5 disappeared first, dropping **group 8** was still optimal and dropping group 7 cost more.

## How it works

1. **Score each subset.** Fit a model for every subset of feature groups and evaluate it on two validation cohorts.
2. **Choose a pair with Segment.** Score each pair across feature budgets as the cohort mix changes. Pick the pair that stays closest to the best choice in the worst case.
3. **Choose one group with All.** Compare choosing now with waiting to see which other group disappears. Pick the group with the smallest worst-case cost of choosing early.

<details>
<summary>How does MinPI calculate the two costs?</summary>

**Pair selection.** At cohort share $t$, let $F_B(t)$ be the weighted sum of the best scores at each budget after removing pair $B$. Segment minimizes the worst gap to the best pair's score $F^\star(t)$.

```math
R(B)=\max_{0\le t\le 1}\big[F^\star(t)-F_B(t)\big]
```

**Advance selection.** If group $h$ disappears, the best partner gives risk $m_h$. Committing to $i$ gives risk $R_{ih}$. The worst extra cost equals the negative of the conditional power index.

```math
-P_i^{(1)}=\max_{h\ne i}(R_{ih}-m_h)
```

</details>

## Results

Across **11 datasets** with five splits each, Segment reduced mean loss by **17–30%** compared with threshold MinPI. All reduced the cost of choosing early by **6–9%** compared with Initial, which picks randomly among groups in optimal pairs.

The table shows mean test costs multiplied by 1,000. Lower is better.

| Model | Threshold → Segment | Initial → All |
| :--- | ---: | ---: |
| Linear | 21.03 → **14.72** | 10.41 → **9.76** |
| CART | 26.07 → **21.61** | 16.05 → **14.60** |
| LightGBM | 20.87 → **14.86** | 9.27 → **8.62** |

<details>
<summary>How does All compare with cheaper ways to choose one group?</summary>

Among these four methods, grouped permutation importance (PFI) led on Linear and All led on both tree models.

| Method | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| Backward elimination | 10.77 | 18.76 | 10.92 |
| Grouped PFI | **9.45** | 16.26 | 8.99 |
| ShapG | 14.22 | 17.35 | 11.83 |
| **All** | 9.76 | **14.60** | **8.62** |

PFI and ShapG use the same splits as the main experiment here, so their values differ slightly from Table A7.

</details>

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
