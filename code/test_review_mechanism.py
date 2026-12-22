"""Independent small cases for the predecessor and population identity checks."""

import numpy as np

from review_mechanism import EPS, envelope, predecessor_costs, signatures, ties
from segment import solve_segment


def test_additive_example():
    weights = [0.1, 0.3, 0.6]
    u = [sum(w for i, w in enumerate(weights) if m & 1 << i) for m in range(8)]
    risk = solve_segment(u, u, n=3, r=2)["risks"]
    positive_budget_weight = 2 / 3 + 0.1
    assert abs(risk[3]) < EPS
    assert abs(risk[5] - 0.3 * positive_budget_weight) < EPS
    assert abs(risk[6] - 0.5 * positive_budget_weight) < EPS
    initial, matrix = predecessor_costs(risk)
    assert initial[1] == 0
    assert abs(matrix[1][2] - 0.2 * positive_budget_weight) < EPS
    assert matrix[2][1] > matrix[1][2]
    assert ties(matrix[1], largest=True) == [2]


def test_all_tied_predecessors():
    initial, matrix = predecessor_costs({3: 0.15, 5: 0.15, 6: 0.15})
    assert not any(initial)
    assert ties(matrix[0], largest=True) == [1, 2]
    assert all(i not in row for i, row in enumerate(matrix))


def test_equal_regret_need_not_keep_same_models():
    u = np.zeros(256)
    u[1] = u[2] = 0.5
    values = envelope(u, 2)
    assert values[5] == values[6]
    assert signatures(u, [5]) != signatures(u, [6])
    assert abs(values[5] - 0.5 * (7 / 8 + 0.1)) < EPS
