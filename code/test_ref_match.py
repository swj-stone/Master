"""Independent checks of the separation and the changed reference."""

from fractions import Fraction as F
from itertools import permutations

from commitment import assess
from ref_match import family, reversal, six_table, summarize


def test_original_example_resolved_by_averages():
    data = family(4)
    assert data["relabelings"] == 8
    assert data["minimax_expected_excess"] == F(27, 80)
    row = data["witnesses"][1]
    assert row["shapley"] == [F(1, 8), F(3, 8), F(1, 4), F(1, 4)]
    assert row["banzhaf"] == [F(3, 16), F(9, 16), F(3, 8), F(3, 8)]
    assert row["mean"] == [F(1, 10), F(2, 5), F(1, 4), F(1, 4)]


def test_matching_family_separates_semivalues():
    data = family(6)
    assert data["relabelings"] == 48
    assert data["common"]["optimal"] == [[1, 2], [3, 4], [5, 6]]
    assert data["minimax_expected_excess"] == F(13, 144)
    # Every group has identical size-layer means. Thresholded edge counts may differ.
    u = six_table()
    orders = list(permutations(range(1, 7)))
    for i in range(1, 7):
        total = F(0)
        for p in orders:
            before = frozenset(p[: p.index(i)])
            total += u[before | {i}] - u[before]
        assert total / len(orders) == F(1, 6)
    assert family(6, F(49, 100))["minimax_expected_excess"] == F(637, 3600)


def test_switch_is_directional():
    row = reversal()
    assert row["H"]["rows"] == [
        [None, F(1, 2), F(2, 5)],
        [F(3, 5), None, F(2, 5)],
        [F(1), F(9, 10), None],
    ]
    assert row["G"]["optimal"] == [2] and row["H"]["optimal"] == [3]
    assert row["row_spans"] == [F(1, 2), F(1, 2), 0]


def test_solver_matches_all_six_group_pair_risks():
    u = six_table()

    def mask(s):
        return sum(1 << (i - 1) for i in s)

    scores = [float(u[s]) for s in sorted(u, key=mask)]
    check = assess(scores, scores)
    data = summarize(u, 6)
    for i, cost in enumerate(data["conditional"]):
        assert abs(check["power"][1][i] + float(cost)) < 1e-12
        for j, risk in enumerate(data["risks"][i]):
            if i != j:
                assert abs(check["risks"][(1 << i) | (1 << j)] - float(risk)) < 1e-12
