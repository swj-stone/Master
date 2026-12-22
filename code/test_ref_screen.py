"""Checks for the same-table restriction in the Discussion (global reference)."""

import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np

from dispatch_sim import conditional
from ref_risk import _conditional
from review_ties import EPS, argmin


def test_restriction_bound_and_ties():
    # All 4^6 symmetric four-group tables with off-diagonal entries 0, 1, 2, 3.
    pairs = list(combinations(range(4), 2))
    r = np.full((4, 4), np.inf)
    examples = set()
    for values in product(range(4), repeat=len(pairs)):
        for (i, h), v in zip(pairs, values, strict=True):
            r[i, h] = r[h, i] = v
        initial = r.min(axis=0) - min(values)
        cost, _ = _conditional(r)
        assert (cost >= initial).all()
        inside = initial == 0
        if inside.all():
            examples.add("all")
            continue
        g = initial[~inside].min()
        c = cost[inside].min()
        assert 0 <= c - cost.min() <= max(0, c - g)
        outside = cost[~inside].min()
        if g > c:
            assert outside > c
            examples.add("strict")
        if g == c and outside == c:
            examples.add("tie")
        if g < c:
            examples.add("gain" if outside < c else "no gain")
    assert examples == {"all", "strict", "tie", "gain", "no gain"}


def test_breast_cancer_first_rotation():
    path = Path(__file__).resolve().parents[1] / "analysis/review/mechanism/pairs.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        risks = {
            (1 << (int(row["i"]) - 1)) | (1 << (int(row["h"]) - 1)): float(
                row["validation_risk"]
            )
            for row in csv.DictReader(stream)
        }
    assert len(risks) == 28
    scores = conditional(risks)
    initial, cost = scores["p0"], scores["p1"]
    inside = argmin(initial)
    assert inside == [6, 7]  # Group labels 7 and 8 in the paper.
    g = min(v for i, v in enumerate(initial) if i not in inside)
    c = min(cost[i] for i in inside)
    assert g > c + EPS
    assert argmin(cost) == argmin(cost, inside) == [6]
    assert [round(1000 * x, 3) for x in (g, c, cost[7])] == [0.724, 0.305, 0.738]
