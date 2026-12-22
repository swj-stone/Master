from random import Random

import numpy as np
import pytest
from anchor import (
    anchor_seeds,
    harmful_width,
    METHODS,
    VARIANTS,
    FILTERS,
    order_by_risk,
    forward,
)
from bench_data import EXTRA, load_data, prepare
from compare_selectors import design, final_scores
from fronts import front
from panels import _row_groups


def test_width_integrates_minimum_over_thresholds():
    assert harmful_width(
        [(0.8, 0.3), (0.7, 0.4), (0.4, 0.5), (0.97, 0.9)]
    ) == pytest.approx(0.57)
    assert harmful_width([(1.2, 0.9), (0.25, -0.3), (0.25, -0.3)]) == pytest.approx(
        0.35
    )
    rng = Random(12)
    for _ in range(100):
        pairs = [(rng.random(), rng.random()) for _ in range(4)]
        ends = sorted({0.0, 1.0, *(x for pair in pairs for x in pair)})
        integrated = 0
        for lo, hi in zip(ends, ends[1:]):
            t = (lo + hi) * 0.5
            minimum = min(int(b >= t) - int(a >= t) for a, b in pairs)
            if minimum == -1:
                integrated += hi - lo
        assert harmful_width(pairs) == pytest.approx(integrated)


def test_width_vs_worst_margin():
    pairs = {
        0: [(0.8, 0.6), (0.5, 0.35), (0.65, 0.68)],
        1: [(0.8, 0.56), (0.5, 0.6), (0.65, 0.68)],
    }
    assert order_by_risk(pairs, "anchor", 0.9) == [1, 0]
    assert order_by_risk(pairs, "max_drop", 0.9) == [0, 1]
    assert order_by_risk(pairs, "no_penalty", 0.9) == [0, 1]


@pytest.mark.parametrize("n", [8, 10, 30, 100])
def test_identical_anchor_cost_and_no_exclusion(n):
    def f(m):
        return m.bit_count() / n

    seeds, info = anchor_seeds(n, f)
    assert info["anchors"] == [0, 1, 3, 7]
    assert info["initial"] == 4 * n - 4
    for name in VARIANTS:
        assert len(seeds[name]) == 5 * n - 9
        assert len(info["orders"][name]) == n - 3
        assert max(seeds[name]) == 2**n - 1
        assert set(info["orders"][name]) == set(range(3, n))
    assert len(forward(n, f, 8 * n + 2, 11)) == min(8 * n + 2, 1 + n * (n + 1) // 2)


def test_all_decisions_locked_before_testing():
    def utility(m):
        return 0.4 + 0.05 * m.bit_count()

    orders = {m: list(range(8)) for m in FILTERS}
    plan = design(8, utility, utility, orders, 17, 0.005)
    masks = set()
    for r in plan["records"]:
        assert [s["method"] for s in r["searches"]] == list(METHODS)
        for s in r["searches"]:
            assert len(set(s["masks"])) == 66
            for part, ls in (
                ("front", s["masks"]),
                ("initial_front", s["masks"][: s["initial"]]),
            ):
                assert front({m: utility(m) for m in ls}, 8) == s[part]
                masks.update(s[part])
    seen = set()

    def adversarial(m):
        seen.add(m)
        return 1 - utility(m)

    res = final_scores(plan, adversarial)
    assert seen == masks
    for r, out in zip(plan["records"], res):
        for s, result in zip(r["searches"], out["fronts"]):
            assert s["front"] == list(result["scores"])


@pytest.mark.parametrize("name", EXTRA)
def test_new_tasks_grouping_and_partition(name):
    x, y, folds = load_data(name)
    seen = {}
    for g, f in zip(_row_groups(x), folds):
        assert seen.setdefault(g, f) == f
    for fold in range(5):
        parts, groups, labels = prepare(name, x, y, folds, fold, 100)
        assert len(labels) == len(groups) >= 8
        assert np.allclose(parts["fit"][0].mean(axis=0), 0, atol=1e-12)
        assert np.array_equal(parts["test"][2], np.flatnonzero(folds == fold))
        assert len(np.unique(parts["test"][1])) > 1
