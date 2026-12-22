# MinPI Empirical Pipeline (v2)

Reproducible two-stage empirical pipeline for *"Min-Marginal Power Indices for Multi-Objective Feature Selection"* (`paper-v2/paper/`).

## Directory Layout

Place `v2/` directly under the `MinPI/` repository root (alongside `code/`, `configs/`, `data/`, and `paper-v2/`):

- `protocol.py`: Unified task loader, 5-fold rotation & PC1/random cohort splits, 8-group correlation bisection, and predictor configurations (`Linear`, `CART`, `LightGBM`).
- `menus_and_eval.py`: Exact envelope menu evaluation, Eq. (9) `Delete + Choose` decomposition, upstream ranking rules, and $r=2,3$ advance nomination evaluators.
- `stage1_build_tables.py`: Stage 1 fits and caches $2^8=256$ subset utility vectors per panel (`v2/outputs/stage1/`).
- `stage2_evaluate_rules.py`: Stage 2 locks validation menus/decisions (`lock.json`), evaluates upstream joint deletion and downstream $r=2,3$ advance nomination with 50,000 task-bootstrap intervals (`v2/outputs/stage2/`).
- `stage3_simulations.py`: Stage 3 runs the 500-seed paired Gaussian proxy correlation sweep ($\rho \in [0, 0.99]$) and nonlinear threshold-interaction substitution study (`v2/outputs/stage3/`).
- `stage4_tables_figures.py`: Stage 4 renders exploratory summary tables and diagnostic plots (`v2/outputs/assets/`).
- `eval_external_baselines.py` & `build_external_table.py`: Evaluates greedy sequential backward elimination (`SBE`), grouped permutation feature importance (`PFI`), and single-model no-retraining `ShapG` (`Complete-to-Sparse` graph + interventional group-permutation masking), exporting `paper-v2/paper/external-baselines.tex` (`Table A7`).
- `build_paper_v2_assets.py`: Exports all 11-task LaTeX table fragments (`tasks.tex`, `rows-joint.tex`, `rows-nomination.tex`, `detail-joint.tex`, `detail-nomination.tex`, `parts.tex`, `quotas.tex`, `triple.tex`, `compare-ref.tex`) and Gnuplot-styled figures (`paired-risk.pdf`, `withdrawals.pdf`, `substitution.pdf`) directly into `paper-v2/paper/`.
- `run_v2.py`: One-click CLI runner (`check`, `smoke`, `stage1`, `stage2`, `stage3`, `stage4`, `external`, `paper-assets`, `all`).

## Quick Reproduction

```bash
pip install -r v2/requirements-v2.txt

# 1. Verify environment and local dataset mirrors
python -B v2/run_v2.py check

# 2. Run full pipeline (or individual stages: stage1, stage2, stage3, external, paper-assets)
python -B v2/run_v2.py all --workers 8

# 3. Compile unified manuscript + appendix (main body + Limitations + References + Appendix A-F)
cd paper-v2/paper && latexmk -pdf main.tex
```
