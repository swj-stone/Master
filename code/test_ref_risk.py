"""Independent enumeration of directed risks at all exact score crossings."""

from fractions import Fraction
from itertools import combinations, pairwise
import json
from random import Random

import numpy as np
import pytest

from dispatch_menu import evaluate, freeze
from ref_risk import costs, locked, segment
from segment import solve_segment


def brute(n, a, b, x, y):
    """Select within each validation interval; score both ends under external tables.

    All four input arrays are in integer eighths. With x=a,y=b this
    independently computes validation or reselection risk as well.
    """
    points = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(1 << n), 2):
        d0, d1 = a[i] - a[j], b[i] - b[j]
        if d0 * d1 < 0:
            points.add(Fraction(d0, d0 - d1))
    masks = sorted(range(1 << n), key=lambda m: (m.bit_count(), m))
    pairs = [d for d in masks if d.bit_count() == 2]
    allowed = {
        d: [
            [m for m in masks if not d & m and m.bit_count() <= j] for j in range(n + 1)
        ]
        for d in pairs
    }
    weights = [10] * n + [n]
    out = {(h, i): 0 for h in range(n) for i in range(n) if i != h}
    for lo, hi in pairwise(sorted(points)):
        probe = (lo + hi) / 2
        p, q = probe.numerator, probe.denominator
        val = [(q - p) * u + p * v for u, v in zip(a, b, strict=True)]
        winners = {
            d: [max(row, key=val.__getitem__) for row in rows]
            for d, rows in allowed.items()
        }
        for endpoint in (lo, hi):
            p, q = endpoint.numerator, endpoint.denominator
            test = [(q - p) * u + p * v for u, v in zip(x, y, strict=True)]
            phi = {
                d: sum(
                    w * max(test[m] for m in row)
                    for w, row in zip(weights, rows, strict=True)
                )
                for d, rows in allowed.items()
            }
            payoff = {
                d: sum(w * test[m] for w, m in zip(weights, models, strict=True))
                for d, models in winners.items()
            }
            for h in range(n):
                best = max(v for d, v in phi.items() if d & (1 << h))
                for i in range(n):
                    if i != h:
                        loss = best - payoff[(1 << h) | (1 << i)]
                        out[h, i] = max(out[h, i], Fraction(loss, 80 * n * q))
    return out


def check(result, expected):
    rows = result["restricted"]
    n = len(rows)
    assert np.isposinf(rows.diagonal()).all()
    for h, i in expected:
        assert abs(rows[h, i] - float(expected[h, i])) < 1e-12
    row_ranges = []
    pred = costs(result)
    for h in range(n):
        shifts = [
            result["global"][(1 << h) | (1 << i)] - float(expected[h, i])
            for i in range(n)
            if i != h
        ]
        row_ranges.append(max(shifts) - min(shifts))
    assert abs(result["bound"] - max(row_ranges)) < 1e-12
    for i in range(n):
        loss = [
            expected[h, i] - min(expected[h, j] for j in range(n) if j != h)
            for h in range(n)
            if h != i
        ]
        assert abs(pred["p1"][i] - float(max(loss))) < 1e-12
        assert abs(pred["mean"][i] - float(sum(loss) / (n - 1))) < 1e-12


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_all_crossings(n):
    rng = Random(4900 + n)
    a, b = [rng.choices(range(9), k=1 << n) for _ in range(2)]
    curves = np.asarray([a, b]) / 8
    result = segment(*curves, n)
    check(result, brute(n, a, b, a, b))
    assert result["global"] == pytest.approx(
        solve_segment(*curves, n)["risks"], abs=1e-12
    )


def test_menu_independent_enumeration():
    rng = Random(74094)
    a, b, x, y = [rng.choices(range(9), k=256) for _ in range(4)]
    first, second, u, v = np.asarray([a, b, x, y]) / 8
    menus = json.loads(json.dumps(freeze(first, second)))
    result = locked(menus, u, v)
    check(result, brute(8, a, b, x, y))
    original = evaluate(menus, u, v)
    assert result["global"] == pytest.approx(
        {d: values["policy"] for d, values in original.items()}, abs=1e-12
    )


def test_left_limit_can_determine_directed_risk():
    a, b, x, y = np.zeros((4, 256))
    a[1] = b[2] = x[1] = x[4] = y[4] = 1
    x[2] = y[2] = 0.9
    # The menu picks 1 while t<1/2, and 2 at t=1/2 and above.
    # The challenger can always retain 4 when h=6 or h=7.
    result = locked(freeze(a, b), x, y)
    assert result["restricted"][6, 7] == pytest.approx(0.5 * (7 / 8 + 0.1))
    assert result["restricted"][7, 6] == pytest.approx(0.5 * (7 / 8 + 0.1))


def test_reference_reverses_unique_nomination():
    a, b = np.zeros((2, 8))
    a[1], b[2], a[4], b[4] = 1, 0.9, 0.4, 0.4
    result = segment(a, b, 3)
    w = 2 / 3 + 0.1
    np.testing.assert_allclose(
        result["restricted"] / w,
        [[np.inf, 0.5, 0.4], [0.6, np.inf, 0.4], [1, 0.9, np.inf]],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.array(costs(result)["p1"]) / w, [0.2, 0.1, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        np.array(costs(result, "global")["p1"]) / w, [0.1, 0, 0.4], atol=1e-12, rtol=0
    )


def test_single_table_invariance_and_frozen_validation():
    rng = np.random.default_rng(93301)
    for _ in range(4):
        a, b, x, y = rng.random((4, 256))
        one = segment(a, a)
        assert one["bound"] < 1e-12
        for k, v in costs(one).items():
            np.testing.assert_allclose(v, costs(one, "global")[k], atol=1e-12, rtol=0)
        menus = freeze(a, b)
        np.testing.assert_allclose(
            locked(menus, a, b)["restricted"],
            segment(a, b)["restricted"],
            atol=1e-12,
            rtol=0,
        )
        assert np.all(
            segment(x, y)["restricted"] <= locked(menus, x, y)["restricted"] + 1e-12
        )
