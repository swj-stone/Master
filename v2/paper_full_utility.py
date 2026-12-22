"""Compare full and six-group models on the same external examples, using v2 locks.

From Icomp, run ../venv/Scripts/python.exe -B v2/paper_full_utility.py.
This is a descriptive fixed-size comparison, separate from multi-budget loss L.
Every selected pair is scored using all six surviving groups. For a nomination
the second withdrawal is uniform over the other seven groups. In both cases,
average uniformly over validation ties and weight each external cohort by 1/2.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "outputs"
S1, S2 = ROOT / "stage1", ROOT / "stage2"
N = 8
FULL = (1 << N) - 1
PAIRS = {(1 << i) | (1 << h) for i, h in combinations(range(N), 2)}
FAMILIES = ("linear", "cart", "lgbm")
REGIMES = ("pc", "random")
RULES = {
    "joint": {
        "segment", "two_views", "joint", "coupled", "banzhaf", "robust_banzhaf",
        "shapley", "minpi", "min_delta", "single", "uniform",
    },
    "nomination": {
        "initial", "restricted", "all", "mean", "center", "banzhaf_tie",
        "banzhaf", "single", "uniform",
    },
}
GROUP = ["family", "regime", "panel", "method"]
EPS = 1e-12


def check_equal(a, b, tol=EPS):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def panel_values(locked, scores):
    # In the lock, joint actions are deletion masks and nominees are group IDs.
    joint = locked["upstream"]["chosen"]
    nom = locked["nomination_r2"]["nominees"]
    assert set(joint) == RULES["joint"] and set(nom) == RULES["nomination"]
    assert set(joint["uniform"]) == PAIRS and set(nom["uniform"]) == set(range(N))
    pair_u = {d: scores[FULL ^ d] for d in PAIRS}
    nominee_u = {
        i: fmean(pair_u[(1 << i) | (1 << h)] for h in range(N) if h != i)
        for i in range(N)
    }
    # Averaging over ordered withdrawals must reproduce uniform unordered pairs.
    check_equal(fmean(pair_u.values()), fmean(nominee_u.values()))
    for panel, choices, lookup in (
        ("joint", joint, pair_u), ("nomination", nom, nominee_u),
    ):
        yield panel, "empty", scores[0]
        yield panel, "full", scores[FULL]
        for method, picked in choices.items():
            assert picked and len(picked) == len(set(picked))
            assert set(picked) <= lookup.keys()
            yield panel, method, fmean(lookup[p] for p in picked)


def fold_scores():
    raw = (S2 / "lock.json").read_bytes()
    assert sha256(raw).hexdigest() == (S2 / "lock.sha256").read_text().strip()
    lock = json.loads(raw)
    health = pd.read_csv(S2 / "health_check_tasks.csv").set_index("task_id")
    assert health.index.is_unique and len(health) == 14 and health.n_folds.eq(5).all()
    assert set(lock) == {f"{task}-{k}.json" for task in health.index for k in range(5)}
    rows = []
    for name, info in lock.items():
        ref = info["validation_sha256"]
        assert sha256((S1 / "validation" / name).read_bytes()).hexdigest() == ref
        ext = json.loads((S1 / "external" / name).read_bytes())
        task, fold = info["task_id"], info["fold_id"]
        assert ext["validation_sha256"] == ref
        assert (ext["task_id"], ext["fold_id"]) == (task, fold)
        assert name == f"{task}-{fold}.json"
        for family in FAMILIES:
            for regime in REGIMES:
                tables = ext["families"][family][regime]
                ab = np.array([tables["first"], tables["second"]], dtype=float)
                assert ab.shape == (2, FULL + 1) and np.isfinite(ab).all()
                assert np.min(ab) >= 0 and np.max(ab) <= 1
                u = ab.mean(axis=0)
                if regime == "pc":
                    original = ext["summary"][family]
                    check_equal([u[0], u[FULL], u[FULL] - u[0]],
                                [original[k] for k in ("u_empty_tst", "u_full_tst", "delta_u_tst")])
                plan = info["families"][family][regime]
                for panel, method, utility in panel_values(plan, u):
                    rows.append(dict(task_id=task, fold_id=fold, family=family,
                                     regime=regime, panel=panel, method=method,
                                     utility=utility, full=u[FULL], gap=u[FULL] - utility))
    panels = pd.DataFrame(rows)
    assert not panels.duplicated(["task_id", "fold_id", *GROUP]).any()
    assert len(panels) == 70 * 3 * 2 * (11 + 9 + 4)
    tasks = panels.groupby(["task_id", *GROUP], as_index=False)[["utility", "full", "gap"]].mean()
    for family in FAMILIES:
        part = tasks[(tasks.family == family) & (tasks.regime == "pc") & (tasks.panel == "joint")]
        by_task = part.pivot(index="task_id", columns="method", values="utility").loc[health.index]
        # The original health table rounds external utility to six decimal places.
        check_equal(by_task["empty"], health.u_empty_tst, 5.00001e-7)
        check_equal(by_task["full"], health[f"u_full_{family}"], 5.00001e-7)
    return panels, tasks


def summarize(tasks):
    # Pair by task after averaging rotations, reusing the stage-2 seed for all contrasts.
    task_ids = sorted(tasks.task_id.unique())
    n = len(task_ids)
    draws = np.random.default_rng(819228).integers(n, size=(50_000, n))
    rows = []
    for key, block in tasks.groupby(GROUP):
        tab = block.set_index("task_id").loc[task_ids]
        assert len(tab) == n == 14
        x = tab.gap.to_numpy()
        check_equal(x, tab.full - tab.utility)
        lo, hi = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
        # A win means the evaluated model had higher mean utility than the full model.
        rows.append(dict(zip(GROUP, key), utility=tab.utility.mean(), full=tab.full.mean(),
                         gap=x.mean(), n=n, lo95=lo, hi95=hi, wins=int((x < -EPS).sum()),
                         ties=int((abs(x) <= EPS).sum()), losses=int((x > EPS).sum())))
    summary = pd.DataFrame(rows)
    assert len(summary) == 3 * 2 * 24
    assert (summary.wins + summary.ties + summary.losses == summary.n).all()
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    folds, tasks = fold_scores()
    summary = summarize(tasks)
    dest = ROOT / "manuscript"
    dest.mkdir(exist_ok=True)
    for suffix, frame in [("panels", folds), ("tasks", tasks), ("summary", summary)]:
        target = dest / f"full_{suffix}.csv"
        frame.to_csv(target, index=False, lineterminator="\n")
        print(f"{target.name}   {len(frame)} rows")
