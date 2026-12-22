"""Worst deletion regret along one shared segment of clipped utility tables.

For each deletion d, Phi_d(t) is a nonnegative weighted sum of upper
envelopes of lines. Between its own consecutive knots it is affine. On
that interval max_c Phi_c(t) - Phi_d(t) is convex, so its maximum occurs
at an endpoint. Challenger knots need not be added to d's candidate set.
"""

from functools import lru_cache
from itertools import combinations
from math import comb
from operator import index

import numpy as np

EPS = 1e-12


@lru_cache(maxsize=8)
def _layout(n, r):
    """Rows index deletions, columns index surviving masks in size order."""
    actions = sorted(sum(1 << i for i in group) for group in combinations(range(n), r))
    k = n - r
    masks = np.empty((len(actions), 1 << k), dtype=np.intp)
    for row, deletion in enumerate(actions):
        bits = [1 << i for i in range(n) if not deletion & (1 << i)]
        masks[row] = [sum(c) for j in range(k + 1) for c in combinations(bits, j)]
    starts = np.cumsum([0] + [comb(k, j) for j in range(k)])
    weights = np.full(k + 1, 1.0 / n)
    # The envelope is constant from budget k through n.
    weights[-1] = r / n + 0.1
    return actions, masks, starts, weights


def _knots(lines, k):
    """Distinct interior breakpoints over all budgets for a single action.

    Sort by decreasing first endpoint, preferring the largest second
    endpoint on ties. Any new line that survives dominance has a strictly
    larger second endpoint. Its intersection with the previous top then
    uses a ratio of nonnegative endpoint differences.
    """
    lines.sort(reverse=True)
    knots = set()
    for j in range(1, k + 1):
        hull = []
        for left, right, size in lines:
            if size > j:
                continue
            if hull and (left == hull[-1][0] or right <= hull[-1][1]):
                continue
            while hull:
                a, b, start = hull[-1]
                width = a - left
                t = width / (width + (right - b))
                if t > start:
                    break
                hull.pop()
            hull.append((left, right, t if hull else 0.0))
        knots.update(t for _, _, t in hull if 0.0 < t < 1.0)
    return sorted(knots)


def solve_segment(first, second, n=8, r=2):
    """Return exact segment minimax regret and one maximizing t per deletion.

    Both inputs must be complete, already clipped tables indexed by subset
    mask. One t interpolates ALL models simultaneously. The solver checks
    the two endpoints and the incumbent's own distinct interior knots.
    Witnesses use the first maximizing t. All deletions within 1e-12 of
    the optimal risk are returned, in increasing integer order.
    """
    n, r = index(n), index(r)
    if n < 1 or not 0 <= r <= n:
        raise ValueError("need n >= 1 and 0 <= r <= n")
    tables = np.asarray([first, second], dtype=float)
    if tables.shape != (2, 1 << n) or not np.all((tables >= 0) & (tables <= 1)):
        raise ValueError("expected two complete tables of scores in [0,1]")
    actions, masks, starts, weights = _layout(n, r)
    a, b = tables.tolist()
    lines = [(x, y, m.bit_count()) for m, (x, y) in enumerate(zip(a, b))]
    times = [
        [0.0, *_knots([lines[m] for m in row], n - r), 1.0] for row in masks.tolist()
    ]
    grid = sorted(set().union(*times))
    indices = {t: i for i, t in enumerate(grid)}
    left, right = tables[:, masks]
    regrets = np.empty((len(grid), len(actions)))
    # Share evaluations between incumbents and bound the temporary tensor.
    chunk = max(1, 1_000_000 // masks.size)
    for i in range(0, len(grid), chunk):
        t = np.asarray(grid[i : i + chunk])[:, None, None]
        scores = (1 - t) * left + t * right
        layers = np.maximum.reduceat(scores, starts, axis=2)
        values = (np.maximum.accumulate(layers, axis=2) * weights).sum(axis=2)
        regrets[i : i + len(t)] = values.max(axis=1, keepdims=True) - values

    risks, witnesses, knots = {}, {}, {}
    for j, d in enumerate(actions):
        ids = [indices[t] for t in times[j]]
        best = ids[int(np.argmax(regrets[ids, j]))]
        risks[d] = float(regrets[best, j])
        witnesses[d] = grid[best]
        knots[d] = len(ids) - 2
    value = min(risks.values())
    return dict(
        risks=risks,
        selected=[d for d in actions if risks[d] <= value + EPS],
        witnesses=witnesses,
        value=value,
        knots=knots,
    )
