"""Table A9: compare global and withdrawal-restricted nomination targets."""

from pathlib import Path
from statistics import fmean

import pandas as pd

from experiment.algorithms import reference_risk
from experiment.algorithms.segment_regret import EPS


def compare_references(val_a, val_b, test_a, test_b, menus) -> list[dict]:
    """Lock both validation nominee sets, then cross-score them on each test target."""
    validation = reference_risk.segment(val_a, val_b)

    def nominees(reference):
        costs = reference_risk.costs(validation, reference)["p1"]
        cutoff = min(costs) + EPS
        return [i for i, cost in enumerate(costs) if cost <= cutoff]

    global_picks = nominees("global")
    restricted_picks = nominees("restricted")

    # Use the right-hand model at t=1/2 even when the midpoint is a switch.
    fixed = {}
    for mask, steps in menus.items():
        midpoint = next(models for p, q, models in reversed(steps) if 2 * p <= q)
        fixed[mask] = [[0, 1, midpoint]]

    rows = []
    for metric, risks in (
        ("L", reference_risk.locked(menus, test_a, test_b)),
        ("Fixed", reference_risk.locked(fixed, test_a, test_b)),
        ("Rv", reference_risk.segment(test_a, test_b)),
    ):
        for target, reference in (("G", "global"), ("H", "restricted")):
            costs = reference_risk.costs(risks, reference)["p1"]
            g = fmean(costs[i] for i in global_picks)
            h = fmean(costs[i] for i in restricted_picks)
            rows.append({
                "metric": metric,
                "target": target,
                "changed": int(global_picks != restricted_picks),
                "G_all": g,
                "H_all": h,
                "H_minus_G": h - g,
            })
    return rows


def cross_reference_panels(scores_dir: Path, evaluation_dir: Path) -> pd.DataFrame:
    """Recreate the benchmark rows for both cohort splits from the locked menus."""
    from experiment.reports.quota import iter_locked_panels

    rows = []
    for task, fold, family, regime, va, vb, ta, tb, plan in iter_locked_panels(
        scores_dir, evaluation_dir
    ):
        panel = dict(task_id=task, fold_id=fold, family=family, regime=regime)
        comparisons = compare_references(va, vb, ta, tb, plan["upstream"]["menus"])
        rows.extend({**panel, **comparison} for comparison in comparisons)
    return pd.DataFrame(rows)
