# MinPI experiments

Run commands from the repository root with Python 3.11 or later. Install the dependencies from [requirements.txt](../requirements.txt). The command `python -m experiment --help` lists the available steps. The script form `python experiment/run.py` accepts the same arguments.

## Code guide

| Location | Purpose |
| --- | --- |
| [run.py](run.py) | Run one step or the full pipeline |
| [paths.py](paths.py) | Resolve input and output paths from the repository root |
| [algorithms/](algorithms/) | Solve regret problems and compute conditional power indices |
| [benchmarks/](benchmarks/) | Load datasets, split cohorts, group features and fit predictors |
| [fit_subsets.py](fit_subsets.py) | Score all 256 subsets of eight feature groups for Linear, CART and LightGBM |
| [evaluate_rules.py](evaluate_rules.py) | Freeze validation decisions and evaluate joint deletion and advance nomination |
| [simulations.py](simulations.py) | Run paired linear and nonlinear substitution experiments |
| [baselines/](baselines/) | Implement and compare SBE, grouped permutation importance and ShapG |
| [reports/](reports/) | Render diagnostics and paper figures from cached results |
| [tests/](tests/) | Check the solvers, benchmark protocol, cache and packaging |

## Inputs

The smoke test uses the built-in breast cancer, diabetes and wine datasets. The full study adds digits and ten local CSV files. Set up the following paths under the repository root.

| Location | Files |
| --- | --- |
| `data/raw/` | `abalone.csv`, `credit_card_fraud.csv`, `gisette.csv`, `isolet.csv`, `madelon.csv`, `spambase.csv` |
| `data/statsmodels/datasets/<name>/<name>.csv` | One file for each of `anes96`, `fair`, `randhie` and `star98` |

The [configuration files](../configs/) and [benchmark protocol](benchmarks/protocol.py) specify the expected input hashes. Run `python -m experiment check` to validate the data. The full pipeline also requires the external baseline libraries, including `shapG` and `loguru`.

## Pipeline

Each command below takes the form `python -m experiment COMMAND`. Paths in the last column are relative to the local `result/` directory. Git ignores that directory.

| Command | Action | Output |
| --- | --- | --- |
| `smoke --workers 2` | Test one fold on three tasks and six simulation seeds | `smoke/` |
| `audit --workers 4` | Check the empty and full panels | `subset_scores/quick_health_check.csv` |
| `fit --workers 8` | Fit the benchmark subsets | `subset_scores/validation/`, `subset_scores/external/` |
| `evaluate` | Lock validation choices, then score held-out panels | `rule_evaluation/` |
| `simulate --workers 8` | Run the paired 500-seed simulations | `simulations/` |
| `diagnostics` | Render diagnostic tables and figures | `diagnostics/` |
| `external --workers 8` | Compare the external baselines | `baselines/`, `paper_assets/external-baselines.tex` |
| `paper-assets` | Rebuild paper tables and figures | `paper_assets/` |
| `package` | Bundle available results except smoke tests | `experiment_results.zip` |

Run `python -m experiment all --workers 8` to execute the pipeline from fitting through packaging. Fitting reuses validated score files. Use `--overwrite` to refit them. Keep the same fraud sampling ratio for fitting and the external comparison.

The quota and reference tables also use three previously computed CSV files in `result/supplementary/`. The renderer reads `quota_panels.csv`, `cross_reference_panels.csv` and `simA_reference_summary.csv` when present. The main pipeline does not produce these inputs. The [paper directory](../paper/) contains the complete manuscript and its final tables for independent compilation.

Run `python -m pytest -q` for the test suite. The Abalone integration test requires the corresponding local CSV.
