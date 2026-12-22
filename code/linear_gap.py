"""Exact worst difference of two envelopes with common interval scores.

Run this module directly to compare the linear algorithm with a grid DP.
Neither algorithm requires enumerating the possible score tables.
"""

from collections import deque
from math import isfinite


def _redundant(p, q, r):
    """Is q on or below the chord joining p and r? The x values increase."""
    return (q[1] - p[1]) * (r[0] - q[0]) <= (r[1] - q[1]) * (q[0] - p[0])


class _Hull:
    """Upper envelope of points with decreasing values and decreasing slopes.

    A point (x, y) has actual value y + slope*x + offset. Adding an affine
    function leaves the chord tests unchanged. Only the endpoints are edited.
    """

    def __init__(self):
        self.points = deque([(0, 0)])
        self.slope = self.offset = 0

    def best(self):
        x, y = self.points[0]
        return y + self.slope * x + self.offset

    def append(self, x, value):
        """Activate a new record to the right of the current hull."""
        q = self.points
        point = x, value - self.slope * x - self.offset
        while q and q[-1][1] + self.slope * q[-1][0] + self.offset <= value:
            q.pop()
        while len(q) > 1 and _redundant(q[-2], q[-1], point):
            q.pop()
        q.append(point)

    def advance(self, a, b, h, weight):
        """Raise the low coordinates and add the current layer's payoff."""
        q = self.points
        floor = min(b, max(a, h))
        if len(q) == 1:
            # A singleton needs no deferred shifts. Evaluate its difference
            # directly to avoid subtracting two long cumulative sums.
            x = max(q[0][0], floor)
            q[0] = x, self.best() + weight * (max(a, x) - b)
            self.slope = self.offset = 0
            return
        if q[0][0] < floor:
            x, y = q.popleft()
            first = floor, y + self.slope * (x - floor)
            while q and q[0][0] <= floor:
                q.popleft()
            while len(q) > 1 and _redundant(first, q[0], q[1]):
                q.popleft()
            q.appendleft(first)
        self.slope += weight
        self.offset += weight * (max(0, a - b) - b)
        while len(q) > 1 and q[0][1] - q[1][1] <= self.slope * (q[1][0] - q[0][0]):
            q.popleft()


def gap(a, b, h, w):
    """Maximize sum_j w[j]*(max(a[j],z[j])-max(b[j],z[j])) in linear time.

    a and b are nondecreasing prefixes, both including the shared lower
    bounds. h[j] is the largest shared upper bound at *exactly* size j
    (zero for a missing layer). z[j] is the running maximum of arbitrary
    choices from [0,h[j]]. Include j=0 in all four arrays. Weights must
    be nonnegative. The result can be negative for a fixed challenger.
    """
    low = _Hull()
    high = []  # (right endpoint, value), smallest right endpoint on top
    prev_a = prev_b = 0
    for aj, bj, hj, weight in zip(a, b, h, w, strict=True):
        if not all(map(isfinite, (aj, bj, hj, weight))):
            raise ValueError("nonfinite input")
        if aj < prev_a or bj < prev_b or hj < 0 or weight < 0:
            raise ValueError("need nonnegative inputs and nondecreasing a and b")
        previous = low.best()
        # A high record t > max(prev_a, prev_b) contributes zero while held.
        # When b reaches it, only each constant segment's right endpoint
        # matters because every future payoff is nondecreasing on [0,bj].
        edge = max(prev_a, prev_b)
        while high and high[-1][0] <= bj:
            edge, value = high.pop()
            low.append(edge, value)
        if high and edge < bj:
            low.append(bj, high[-1][1])
        low.advance(aj, bj, hj, weight)

        # Records in (bj,aj] can be capped at bj with no loss, now or later.
        # A new high record t <= hj can start from the best previous state.
        cutoff = max(aj, bj)
        while high and high[-1][0] <= max(cutoff, hj):
            high.pop()
        if hj > cutoff:
            high.append((hj, previous))
        prev_a, prev_b = aj, bj
    return float(low.best())


def _grid_gap(a, b, h, w):
    """Independent O(n²) prefix DP on all breakpoints, for verification."""
    grid = sorted({0, *a, *b, *h})
    values = [0] + [-float("inf")] * (len(grid) - 1)
    for aj, bj, hj, weight in zip(a, b, h, w, strict=True):
        best = -float("inf")
        for i, t in enumerate(grid):
            old = values[i]
            best = max(old, best)
            values[i] = (best if t <= hj else old) + weight * (max(aj, t) - max(bj, t))
    return max(values)


if __name__ == "__main__":
    from itertools import combinations_with_replacement, product
    from random import Random

    # The upper bound obtained by optimizing each layer independently would
    # be positive here. The same shared maximum must serve all three layers.
    assert (
        abs(gap([0, 0.5, 0.5, 0.5], [0, 0, 1, 1], [0, 1, 0, 0], [1 / 3] * 3 + [0.1]))
        < 1e-14
    )
    count = 0
    for length in range(1, 5):
        prefixes = list(combinations_with_replacement(range(3), length))
        for a, b, h in product(prefixes, prefixes, product(range(3), repeat=length)):
            for w in ([1] * length, list(range(length)), [3, 1, 0, 2][:length]):
                expected = _grid_gap(a, b, h, w)
                assert gap(a, b, h, w) == expected, (a, b, h, w, expected)
                count += 1
    print("Exact integer cases", count)

    rng = Random(731)
    largest = 0.0
    for rep in range(5000):
        length = rng.randrange(1, 55)
        scale = (1, 1e-8, 1e-14)[rep % 3]
        base = (1 - scale) * rng.random()
        a, b = [
            sorted(base + scale * rng.random() for _ in range(length)) for _ in range(2)
        ]
        h = [
            base + scale * rng.random() if rng.random() < 0.6 else 0
            for _ in range(length)
        ]
        w = [rng.random() / length for _ in range(length)]
        error = abs(gap(a, b, h, w) - _grid_gap(a, b, h, w))
        assert error < 1e-12, (a, b, h, w, error)
        largest = max(largest, error)
    print("Maximum absolute error on 5000 float cases", largest)
