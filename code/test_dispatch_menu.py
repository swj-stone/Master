"""The test outcome is never used to decide which model to deploy."""

import json

import numpy as np
import pytest

from dispatch_study import PAIRS, backups, costs, robust_banzhaf
from dispatch_menu import freeze, evaluate
from segment import solve_segment


def test_internal_switch_and_one_sided_limit():
    # Keep features 1, 2, and 3. The first wins just before 1/2, the second after.
    a, b, x, y = [[0.0] * 256 for _ in range(4)]
    a[1] = b[2] = 1
    x[1] = 1
    x[2] = y[2] = 0.9
    x[4] = y[4] = 1
    menus = json.loads(json.dumps(freeze(a, b)))
    d = 192
    w = 7 / 8 + 0.1
    got = evaluate(menus, x, y)[d]
    assert got["policy"] == pytest.approx(w * 0.5)
    assert got["t"] == 0.5 and got["side"] == "left"
    assert got["mid"] == pytest.approx(w * 0.1)
    assert got["fixed"] == pytest.approx(w * 0.1)
    assert got["policy"] > got["fixed"]
    assert solve_segment(x, y)["risks"][d] == 0


def test_coincident_switch_and_identical_lines():
    a, b = [[0.0] * 256 for _ in range(2)]
    a[1] = a[2] = b[4] = b[8] = 1.0
    part = freeze(a, b)[192]
    assert part == [[0, 1, [0] + [1] * 6], [1, 2, [0] + [4] * 6]]
    assert freeze([0.5] * 256, [0.5] * 256)[192] == [[0, 1, [0] * 7]]


def test_exact_recovery_and_stability():
    rng = np.random.default_rng(92121)
    for _ in range(20):
        a, b, x, y = rng.random((4, 256))
        menus = freeze(a, b)
        stored = solve_segment(a, b)["risks"]
        assert [s["policy"] for s in evaluate(menus, a, b).values()] == pytest.approx(
            list(stored.values()), abs=1e-12
        )
        measured = evaluate(menus, x, y)
        external = {d: v["policy"] for d, v in measured.items()}
        lower = solve_segment(x, y)["risks"]
        assert all(lower[d] <= external[d] + 1e-12 for d in PAIRS)
        e = [stored[d] - external[d] for d in PAIRS]
        before = np.array(costs(stored)["p1"])
        after = np.array(costs(external)["p1"])
        assert abs(before - after).max() <= max(e) - min(e) + 1e-12
        selected = backups(a, b, stored, solve_segment(a, b, 8, 1)["risks"])
        assert selected["p1"] == [int(before.argmin())] or np.all(
            before[selected["p1"]] <= before.min() + 1e-12
        )
        assert robust_banzhaf(a, b) == robust_banzhaf(b, a)


def test_backups_are_not_simultaneous_choices():
    # Zero first costs for 0,1. Group 2 has slightly higher initial cost,
    # but can be removed at low cost after *any* other first deletion.
    risks = {d: (0 if d == 3 else 0.01 if d & 4 else 0.5) for d in PAIRS}
    assert costs(risks)["p1"][2] == 0.01
    a = [0.5] * 256
    b = backups(a, a, risks, {1 << i: 0.0 for i in range(8)})
    assert b["p1"] == [2] and b["p0"] == [0, 1]
