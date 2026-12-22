"""Tests for conditional costs, singleton ranking and stress accounting."""

import json
from itertools import combinations

import numpy as np

from cohort_study import choose, compare, ranked, PAIRS, mix
from commitment import assess
from cohort_fit import clustered
from segment import solve_segment


def test_joint_separation():
    # Singleton deletion preserves a large winning model for each member of H.
    for n in range(3, 8):
        full = (1 << n) - 1
        for r in range(2, n):
            h = (1 << r) - 1
            score = [0.0] * (1 << n)
            for i in range(r):
                score[1 << i] = 0.99
                score[(full ^ h) | (1 << i)] = 1
            w = (n - 1) / n + 0.1
            single = solve_segment(score, score, n, 1)["risks"]
            assert {b for b, v in single.items() if v == 0} == {
                1 << i for i in range(r)
            }
            joint = solve_segment(score, score, n, r)["risks"]
            assert abs(joint[h] - 0.99 * w) < 1e-12
            assert all(abs(v) < 1e-12 for d, v in joint.items() if d != h)


def test_three_group_identification_boundary():
    n = 8
    full = 255
    for h in (0.0, 0.4, 1.0):
        x = [0.0] * 256
        x[1] = x[full] = 1.0
        x[full ^ 5] = h
        for r in (1, 2, 3):
            p = assess(x, x, r)["power"]
            w = (n - 1) / n + 0.1
            expect = w - (2 / n + 0.1) * h if r < 3 else w
            assert abs(-p[0][0] - expect) < 1e-12


def test_all_ties_and_stress():
    null = dict(first=[0.5] * 256, second=[0.5] * 256)
    selection = choose(null)
    assert all(sorted(v) == PAIRS for v in selection["chosen"].values())
    rng = np.random.default_rng(9881)
    a, b = rng.uniform(size=(2, 256)).tolist()
    plan = json.loads(json.dumps(selection))
    out = compare(plan, dict(first=a, second=b))
    for row in out["metrics"].values():
        assert row["worst"] >= max(row[f"t{i}"] for i in range(0, 101, 25)) - 1e-12
        assert abs(row["worst"] - np.mean(list(out["risks"].values()))) < 1e-12
        assert abs(row["hv"] - (0.11 + 1.1 * mix(a, b, 0.5)[0])) < 1e-12
    assert sorted(ranked([0, 0, 0, 1, 1, 1, 1, 1])) == [
        sum(c) for c in combinations([1, 2, 4], 2)
    ]


def test_all_columns_stay_in_a_group():
    x = np.random.default_rng(94).normal(size=(37, 53))
    groups, _ = clustered(x.T @ x, [[i] for i in range(53)])
    assert len(groups) == 8 and sorted(sum(groups, [])) == list(range(53))
    assert set(map(len, groups)) == {6, 7}
