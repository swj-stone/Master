"""Check the n-group extension of Proposition 1 with one-based labels."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, pairwise
from math import comb

import pytest

from ref_match import matching, six_table, summarize


def zero_edges(n):
    if n % 2:
        return {frozenset((i, i % n + 1)) for i in range(1, n + 1)}
    return matching(n)


def perturbations(n):
    if n % 2:
        trail = [*range(2, n, 2), *range(3, n + 1, 2), 2]
    else:
        trail = [2, 3, 5, 2, 4, *range(7, n, 2), *range(6, n + 1, 2), 2]
    for k, edge in enumerate(pairwise(trail)):
        yield frozenset(edge), 1 if k % 2 == 0 else -1


def test_sparse_trails():
    """Equal signed incidence preserves row sums. A positive edge raises a row maximum."""
    for n in range(6, 1001):
        zeros = zero_edges(n)
        assert Counter(i for e in zeros for i in e) == dict.fromkeys(
            range(1, n + 1), 1 + n % 2
        )
        seen, plus, minus = set(), Counter(), Counter()
        for edge, sign in perturbations(n):
            assert len(edge) == 2 and edge not in zeros and edge not in seen
            seen.add(edge)
            (plus if sign == 1 else minus).update(edge)
        assert plus == minus
        assert set(plus) == set(range(2, n + 1))


@pytest.mark.parametrize("n", range(6, 10))
@pytest.mark.parametrize("eta", [F(1, 4), F(1, 8)])
def test_exact_family(n, eta):
    groups = frozenset(range(1, n + 1))
    zeros, signs = zero_edges(n), dict(perturbations(n))
    scores = {
        frozenset(s): F(k > n - 2)
        for k in range(n + 1)
        for s in combinations(groups, k)
    }
    for pair in combinations(groups, 2):
        edge = frozenset(pair)
        d = F(0) if edge in zeros else F(1, 2) + eta * signs.get(edge, 0)
        scores[groups - edge] = 1 - d
    if n == 6:
        assert scores == six_table(eta)

    weight = F(2, n) + F(1, 10)
    row = F(n - 2 - n % 2, 2)
    total = n * row / 2
    layers = [0] * (n - 3) + [comb(n - 1, 2) - (total - row), row, 0]
    losses = []
    for b in sorted(groups):
        # Rotate a cycle or whole matching pairs, then swap within the first pair if needed.
        offset = b - 1 if n % 2 else 2 * ((b - 1) // 2)
        order = [(i + offset) % n + 1 for i in range(n)]
        if order[0] != b:
            order[0], order[1] = order[1], order[0]
        renamed = {frozenset(order[i - 1] for i in s): v for s, v in scores.items()}
        data = summarize(renamed, n)
        assert set(data["optimal"]) == zeros
        assert all(v == [0] * n for v in data["threshold_minpi"].values())
        assert data["budget"] == [0] * (n - 2) + [1] * 3
        assert data["after_single"] == [data["budget"]] * n
        assert data["initial"] == [0] * n
        assert data["mean"] == [weight * row / (n - 1)] * n
        assert data["raw_layer_sums"] == [layers] * n
        assert data["shapley"] == [F(1, n)] * n
        assert data["banzhaf"] == [sum(layers) / 2 ** (n - 1)] * n
        costs = data["conditional"]
        assert costs == [weight * (F(1, 2) + eta * (i != b)) for i in sorted(groups)]
        losses.append([c - min(costs) for c in costs])

    # Uniform tables give the lower bound, uniform nominations the upper bound.
    lower = min(sum(col) / n for col in zip(*losses, strict=True))
    upper = max(sum(line) / n for line in losses)
    assert lower == upper == F(n - 1, n) * weight * eta
