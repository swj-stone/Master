"""Checks for the evaluator used in the controlled XGBoost benchmark."""

from itertools import product

import pytest

from benchmark import independent, sampled_minima
from game import edge_masks, exact_edges, paths


def test_lazy_preserves_all_three_labels_and_first_witness():
    # All three-feature binary games with a winning grand coalition. Include
    # duplicate rows and vary which context is visited first.
    observed = set()
    for values in product((0.0, 1.0), repeat=7):
        scores = values + (1.0,)
        for offset in range(4):
            edges = [row[offset:] + row + row[:offset] for row in exact_edges(3)]
            eager = sampled_minima(edges, scores.__getitem__, alpha=1, lazy=False)
            lazy = sampled_minima(edges, scores.__getitem__, alpha=1)
            assert lazy["fits"] <= eager["fits"]
            assert eager["labels"] == lazy["labels"]
            assert eager["witnesses"] == lazy["witnesses"]
            observed.update(lazy["labels"])
            for i, row in enumerate(edges):
                changes = [scores[m | (1 << i)] - scores[m] for m in row]
                assert lazy["labels"][i] == min(changes)
                if -1 in changes:
                    first_mask = row[changes.index(-1)]
                    assert lazy["witnesses"][str(i)]["mask"] == first_mask
    assert observed == {-1, 0, 1}


def test_lazy_saves_a_distinct_successor_and_keeps_future_witness():
    scores = [0.2, 0.3, 0.4, 0.4, 0.95, 0.94, 0.0, 1.0]
    edges = [[0, 2, 4], [0], [0]]
    eager = sampled_minima(edges, scores.__getitem__, lazy=False)
    lazy = sampled_minima(edges, scores.__getitem__)
    assert lazy["skipped"] == 1
    assert lazy["fits"] == eager["fits"] - 1
    assert lazy["witnesses"] == {"0": {"mask": 4, "before": 0.95, "after": 0.94}}
    assert lazy["witnesses"] == eager["witnesses"]


def test_complete_scores_each_path_node_exactly_once():
    n, k = 100, 4
    edges = paths(n, k, 731000)
    seen = set()

    def score(m):
        assert m not in seen
        seen.add(m)
        return 1.0 if m.bit_count() % 2 == 0 else 0.0

    result = sampled_minima(edges, score, complete=True)
    assert seen == set(edge_masks(edges))
    assert result["fits"] == len(seen) - 1 <= 1 + k * (n - 1)


@pytest.mark.parametrize("sampler", [independent, paths])
def test_valid_reproducible_schedules(sampler):
    schedule = sampler(100, 4, 123)
    assert schedule == sampler(100, 4, 123)
    assert schedule != sampler(100, 4, 124)
    for i, row in enumerate(schedule):
        assert len(row) == 4
        assert all(0 <= m < 1 << 100 and not m & (1 << i) for m in row)


def test_invalid_input():
    with pytest.raises(ValueError):
        sampled_minima([[0]], lambda _: float("nan"))
    with pytest.raises(ValueError):
        sampled_minima([[0]], lambda _: -0.1)
    with pytest.raises(ValueError):
        sampled_minima([[1]], lambda _: 0.5)
