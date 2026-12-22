"""Synthetic tests and read-only checks of the prospective extra-task decisions."""

import csv
import json

import nom_tasks as study
import numpy as np
import pandas as pd
import pytest


def test_fit_excludes_test_outcomes():
    rng = np.random.default_rng(8109)
    X = pd.DataFrame(rng.normal(size=(175, 12)), columns=list("abcdefghijkl"))
    folds = np.arange(len(X)) % 5
    y = rng.standard_normal(len(X))
    original, (_, _, pred) = study.train("star98", 1, (X, y, folds))
    y[folds == 1] = np.nan
    redacted, (_, _, pred2) = study.train("star98", 1, (X, y, folds))
    assert original == redacted
    np.testing.assert_array_equal(pred, pred2)
    assert original["fit_rows"] == sum(original["sizes"]) == 70
    assert pred.shape == (256, 35, 1)


def test_no_adaptive_cut_when_cohort_is_empty():
    with pytest.raises(ValueError, match="empty PC cohort"):
        study.phase(
            "fair",
            2,
            "test",
            np.array([0, 1]),
            np.array([1, 1]),
            np.arange(2),
            np.ones(2),
            0,
            lambda mask: None,
        )


def test_average_tied_nominees_after_external_evaluation():
    picks = dict(
        initial=[1, 2],
        banzhaf_tie=[1],
        restricted=[2],
        unrestricted=[2, 4],
        mean=[4],
        center=[1],
        uniform=list(range(8)),
    )
    results = study.compare(picks, [0, 0.25, 0.5, 0, 0.125, 0, 0, 0])
    assert results["outside"] == 0.5
    assert results["restricted_minus_initial"] == 0.125
    assert results["unrestricted_minus_restricted"] == -0.1875
    assert results["unrestricted_minus_initial"] == -0.0625
    assert results["unrestricted_minus_mean"] == 0.1875


def test_score_archive_and_independent_nominees():
    directory = study.BASE / "tasks"
    archive = json.loads((directory / "lock.json").read_bytes())
    assert archive["plan"] == study.PLAN
    assert archive["validation"] == study.digest(
        (directory / "validation.json").read_bytes()
    )
    ext = json.loads((directory / "external.json").read_bytes())
    val = json.loads((directory / "validation.json").read_bytes())
    assert ext["lock"] == study.digest((directory / "lock.json").read_bytes())
    for v, dec, t in zip(val, archive["choices"], ext["tests"], strict=True):
        assert min(v["sizes"] + t["sizes"]) > 0
        assert len(v["groups"]) == 8
        for g in study.REGIMES:
            risks = dec[g]["plan"]["risks"]
            arr = np.full((8, 8), np.inf)
            for i in range(8):
                for j in range(i):
                    arr[i, j] = arr[j, i] = risks[str((1 << i) | (1 << j))]
            jmin = arr.min(axis=1)
            cond = np.array(
                [max(arr[i, h] - jmin[h] for h in range(8) if i != h) for i in range(8)]
            )
            initial = np.where(jmin <= jmin.min() + 1e-12)[0]
            restricted = initial[cond[initial] <= cond[initial].min() + 1e-12]
            unrestricted = np.where(cond <= cond.min() + 1e-12)[0]
            sets = dec[g]["nominees"]
            assert sets["initial"] == initial.tolist()
            assert sets["restricted"] == restricted.tolist()
            assert sets["unrestricted"] == unrestricted.tolist()


def test_task_contrasts_and_weights():
    def rows(file):
        with (study.BASE / "tasks" / file).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    folds = rows("folds.csv")
    tasks = rows("tasks.csv")
    summary = rows("summary.csv")
    assert (len(folds), len(tasks), len(summary)) == (80, 16, 4)
    for r in summary:
        f = [
            x for x in folds if (x["regime"], x["metric"]) == (r["regime"], r["metric"])
        ]
        for name in study.TASKS:
            assert sorted(x["fold"] for x in f if x["task"] == name) == list("01234")
        for a, b in study.PAIRS:
            diff = np.mean([float(x[a]) - float(x[b]) for x in f])
            assert float(r[f"{a}_minus_{b}"]) == pytest.approx(diff, abs=1e-14)
