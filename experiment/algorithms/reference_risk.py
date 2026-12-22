"""Pair regret with a global or withdrawal-restricted challenger.

Matrices have zero-based rows h (withdrawal), columns i (nominee) and
infinite diagonal. A restricted challenger must delete h. At each share
it may reselect a different partner, fixed across all measurement budgets.
"""

from functools import lru_cache
from operator import index

import numpy as np

from experiment.algorithms.segment_regret import EPS, _knots, _layout


@lru_cache(maxsize=16)
def _pairs(n):
    ds = _layout(n, 2)[0]
    ends = np.array([[i for i in range(n) if d & (1 << i)] for d in ds])
    by_row = np.array([[j for j, d in enumerate(ds) if d & (1 << h)] for h in range(n)])
    return ends, by_row


def _tables(a, b, n):
    x = np.asarray([a, b], dtype=float)
    if n < 2 or x.shape != (2, 1 << n) or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("Need two complete clipped tables and at least two groups")
    return x


def _values(scores, n):
    """All pair values at all supplied shares. Maximize within each budget first."""
    ds, masks, starts, weights = _layout(n, 2)
    out = np.empty((len(scores), len(ds)))
    chunk = max(1, 1_000_000 // masks.size)
    for start in range(0, len(scores), chunk):
        block = scores[start : start + chunk]
        layers = np.maximum.reduceat(block[:, masks], starts, axis=2)
        out[start : start + len(block)] = (
            np.maximum.accumulate(layers, axis=2) * weights
        ).sum(axis=2)
    return out


def _conditional(matrix):
    excess = matrix - matrix.min(axis=1, keepdims=True)
    np.fill_diagonal(excess, 0)
    return excess.max(axis=0), excess.sum(axis=0) / (len(matrix) - 1)


def _matrix(n, directed):
    x, y = _pairs(n)[0].T
    out = np.full((n, n), np.inf)
    out[x, y], out[y, x] = directed.T
    return out


def costs(result, reference="restricted"):
    """Evaluate the maximum and mean excess for each possible nominee."""
    matrix = result["restricted"]
    if reference == "global":
        n = len(matrix)
        risks = np.array([result["global"][d] for d in _layout(n, 2)[0]])
        matrix = _matrix(n, np.column_stack((risks, risks)))
    elif reference != "restricted":
        raise ValueError(reference)
    worst, mean = _conditional(matrix)
    return {"p1": worst.tolist(), "mean": mean.tolist()}


def _checked(n, global_risks, directed):
    """Check both changes of benchmark on one and the same risk table."""
    if not (
        np.isfinite(global_risks).all()
        and np.isfinite(directed).all()
        and np.all(directed >= -EPS)
        and np.all(directed <= global_risks[:, None] + EPS)
    ):
        raise ArithmeticError("Invalid or reversed benchmark ordering")
    restricted = _matrix(n, directed)
    global_matrix = _matrix(n, np.column_stack((global_risks, global_risks)))
    off_diag = ~np.eye(n, dtype=bool)
    difference = (global_matrix[off_diag] - restricted[off_diag]).reshape(n, n - 1)
    bound = float(np.ptp(difference, axis=1).max())
    for g, h in zip(_conditional(global_matrix), _conditional(restricted), strict=True):
        if np.max(np.abs(g - h)) > bound + EPS:
            raise ArithmeticError("Conditional cost outside oscillation bound")
        for src, dst in ((g, h), (h, g)):
            gap = dst[src <= src.min() + EPS].max() - dst.min()
            if gap > 2 * bound + 2 * EPS:
                raise ArithmeticError("Excess after transferring a minimizer")
    return {
        "global": dict(zip(_layout(n, 2)[0], global_risks.tolist(), strict=True)),
        "restricted": restricted,
        "bound": bound,
    }


def segment(a, b, n=8):
    """Regrets with model reselection, for validation or external scores.

    On an interval between consecutive incumbent knots, both challenger
    envelopes are convex and the incumbent's value is affine. Thus the
    pooled grid gives every maximum without discretizing the workload.
    """
    n = index(n)
    tables = _tables(a, b, n)
    masks = _layout(n, 2)[1]
    lines = [(x, y, m.bit_count()) for m, (x, y) in enumerate(zip(*tables.tolist()))]
    points = {0.0, 1.0}
    for row in masks.tolist():
        points.update(_knots([lines[m] for m in row], n - 2))
    t = np.array(sorted(points))[:, None]
    values = _values((1 - t) * tables[0] + t * tables[1], n)
    ends, by_row = _pairs(n)
    global_risks = (values.max(axis=1, keepdims=True) - values).max(axis=0)
    best = values[:, by_row].max(axis=2)
    directed = (best[:, ends] - values[:, :, None]).max(axis=0)
    return _checked(n, global_risks, directed)


def locked(menus, a, b):
    """Use validation models on both inward limits of each menu interval.

    The challenger can reselect models using (a,b) under either reference.
    Inputs are eight-group menus from dispatch_menu.freeze or their JSON form.
    """
    n = 8
    x, y = _tables(a, b, n)
    ds, _, _, weights = _layout(n, 2)
    ends, by_row = _pairs(n)
    times, models, owners, starts = [], [], [], []
    for k, d in enumerate(ds):
        steps = menus[d] if d in menus else menus[str(d)]
        starts.append(len(times))
        if not steps or steps[0][0] != 0:
            raise ValueError("Missing initial menu")
        for j, (p, q, chosen) in enumerate(steps):
            r, s = steps[j + 1][:2] if j + 1 < len(steps) else (1, 1)
            if not (0 <= p < q and p * s < r * q):
                raise ValueError("Invalid switch order")
            times.extend((p / q, r / s))
            models.extend((chosen, chosen))
            owners.extend((k, k))
    shares, ids = np.unique(times, return_inverse=True)
    t = shares[:, None]
    scores = (1 - t) * x + t * y
    values = _values(scores, n)
    deployed = (scores[ids[:, None], np.asarray(models)] * weights).sum(axis=1)
    global_risks = np.maximum.reduceat(values.max(axis=1)[ids] - deployed, starts)
    best = values[:, by_row].max(axis=2)
    directed = np.maximum.reduceat(
        best[ids[:, None], ends[owners]] - deployed[:, None], starts, axis=0
    )
    return _checked(n, global_risks, directed)
