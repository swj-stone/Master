"""A validation-only certificate for approximating segment regret at its endpoints."""

from operator import index

import numpy as np

from experiment.algorithms.segment_regret import _layout


def _winners(tables, masks, starts):
    """Return each endpoint winner by budget, breaking ties at the opposite end."""
    rank = np.empty(tables.shape[1], dtype=np.intp)
    ids = np.arange(rank.size)
    for primary, other in ((0, 1), (1, 0)):
        order = np.lexsort((tables[other], tables[primary]))
        rank[order] = ids
        by_size = np.maximum.reduceat(rank[masks], starts, axis=1)
        yield order[np.maximum.accumulate(by_size, axis=1)]


def _upper(e0, e1, a, b, weights):
    """Maximize (1-t)e0 + t e1 + sum_j w_j min((1-t)a_j, t b_j)."""
    total = a + b
    times = np.divide(a, total, out=np.zeros_like(a), where=total > 0)
    order = np.argsort(times, axis=1)
    t = np.take_along_axis(times, order, axis=1)
    x = np.take_along_axis(a * weights, order, axis=1)
    y = np.take_along_axis(b * weights, order, axis=1)
    # At each crossing, the terms through that crossing contribute their
    # decreasing branches. Later terms still use their increasing branches.
    left = x.cumsum(axis=1)
    right = np.zeros_like(y)
    right[:, :-1] = y[:, :0:-1].cumsum(axis=1)[:, ::-1]
    values = (1 - t) * (e0[:, None] + left) + t * (e1[:, None] + right)
    return np.maximum(np.maximum(e0, e1), values.max(axis=1))


def bounds(first, second, n=8, r=2) -> dict[int, tuple[float, float]]:
    """Return {deletion mask: (endpoint regret, upper bound on segment regret)}.

    Use complete, already clipped validation tables indexed by subset mask.
    The best competing payoff is convex along the common segment, so its
    endpoint chord is an upper bound. For the incumbent, the better of its
    two endpoint models at each budget gives a lower bound. The difference
    is a concave piecewise-linear majorant of regret, maximized at a boundary
    or a switch between the two endpoint models. No test scores are needed.
    """
    n, r = index(n), index(r)
    if n < 1 or not 0 <= r <= n:
        raise ValueError("need n >= 1 and 0 <= r <= n")
    tables = np.asarray([first, second], dtype=float)
    if tables.shape != (2, 1 << n) or not np.all((tables >= 0) & (tables <= 1)):
        raise ValueError("expected two complete tables of scores in [0,1]")
    actions, masks, starts, weights = _layout(n, r)
    s0, s1 = _winners(tables, masks, starts)
    first_best, second_best = tables[0, s0], tables[1, s1]
    payoff0 = (first_best * weights).sum(axis=1)
    payoff1 = (second_best * weights).sum(axis=1)
    e0, e1 = payoff0.max() - payoff0, payoff1.max() - payoff1
    a = first_best - tables[0, s1]
    b = second_best - tables[1, s0]
    lower = np.maximum(e0, e1)
    upper = _upper(e0, e1, a, b, weights)
    return {
        mask: (float(lo), float(hi))
        for mask, lo, hi in zip(actions, lower, upper, strict=True)
    }
