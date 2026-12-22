"""Synthetic switch and tie checks for the frozen-menu accounting."""

from fractions import Fraction as F

from dispatch_menu import freeze
from review_decomposition import W, envelopes, sweep


def action(va, vb, x, y):
    # The withdrawn pair is {1,2}. Surviving singleton masks include 4, 8, 16.
    data = [[row.get(m, 0) for m in range(256)] for row in (va, vb, x, y)]
    p = freeze(*data[:2])[3]
    q = freeze(*data[2:])[3]
    return sweep(3, p, q, envelopes(*data[2:]))


def test_supremum_only_from_left():
    row = action({4: 1}, {8: 1}, {4: 0.5, 8: 0.75, 16: 1}, {8: 0.75, 16: 1})
    assert row["policy"] == row["choice"] == W * F(3, 4)
    assert row["t"] == 0.5 and row["side"] == "left" and row["left_only"]
    assert row["attainable"] == row["oracle"] == 0


def test_equal_losses_at_switch_prefer_actual_side():
    row = action({4: 1}, {8: 1}, {4: 1, 16: 1}, {8: 1, 16: 1})
    assert row["policy"] == W / 2 and row["maximizing_sites"] == 2
    assert row["t"] == 0.5 and row["side"] == "right" and not row["left_only"]


def test_plateau_has_interior_component_extreme():
    row = action({4: 1}, {4: 1}, {1: 1, 4: 0.125, 8: 1}, {1: 1, 4: 0.125, 16: 1})
    assert row["t"] == 0 and row["side"] == "right"
    assert row["attainable"] == row["attainable_min"] == 0
    assert row["attainable_max"] == row["oracle"] == W / 2
    assert row["choice"] == row["choice_max"] == W * F(7, 8)
    assert row["choice_min"] == W * F(3, 8)
    assert row["choice"] != row["policy"] - row["oracle"]


def test_at_one_only_left_limit_exists():
    row = action({4: 1}, {4: 1}, {1: 1, 4: 1}, {1: 1})
    assert row["t"] == 1 and row["side"] == "left" and not row["left_only"]
    assert row["policy"] == row["attainable"] == W and row["choice"] == 0
