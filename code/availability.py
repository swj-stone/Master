"""Minimum marginals of group unavailability on a finite scored archive.

A bit in D means that the group is unavailable. All cardinalities use the
original n. No estimator or model is fitted in this module.
"""

from functools import lru_cache
from itertools import combinations
from math import fsum, isfinite
from operator import index


def union_length(intervals):
    """Lebesgue measure of the union of (low, high] intervals."""
    end = 0.0
    pieces = []
    for low, high in sorted(intervals):
        if high > end:
            pieces.append(high - max(end, low))
            end = high
    return fsum(pieces)


class Archive:
    def __init__(self, scores, n):
        self.n = n = index(n)
        if n < 1 or 0 not in scores:
            raise ValueError("require n >= 1 and a scored empty model")
        self.weights = (1 / n,) * n + (0.1,)
        buckets = [[] for _ in self.weights]
        for mask, value in scores.items():
            mask = index(mask)
            if not 0 <= mask < (1 << n) or not isfinite(value):
                raise ValueError("invalid mask or nonfinite utility")
            buckets[mask.bit_count()].append((min(1.0, max(0.0, float(value))), -mask))
        for bucket in buckets:
            bucket.sort(reverse=True)

        @lru_cache(None)
        def envelope(deleted):
            if not 0 <= index(deleted) < (1 << n):
                raise ValueError("deleted mask outside panel")
            best = -1.0
            winners = []
            for bucket in buckets:
                for utility, neg_mask in bucket:
                    if utility <= best:
                        break
                    if not ((-neg_mask) & deleted):
                        best, winner = utility, -neg_mask
                        break
                winners.append((best, winner))
            return tuple(winners)

        self.envelope = envelope

    def loss(self, deleted):
        """Hypervolume originally attainable minus that attainable without D."""
        return fsum(
            w * (a - b)
            for w, (a, _), (b, _) in zip(
                self.weights, self.envelope(0), self.envelope(deleted), strict=True
            )
        )

    def intervals(self, i, j, k):
        """Yield depth and endpoints. Branch only on a best fallback's members."""
        if not (0 <= i < self.n and 0 <= j <= self.n and 0 <= k < self.n):
            raise ValueError("bad group, budget or withdrawal order")
        bit = 1 << i
        pending = [0]
        seen = {0}
        for d in pending:
            depth = d.bit_count()
            high = self.envelope(d)[j][0]
            low, fallback = self.envelope(d | bit)[j]
            yield depth, low, high
            if depth == k:
                continue
            # If later withdrawals leave this winner intact the lower
            # endpoint stays fixed and the upper endpoint can only decrease.
            while fallback:
                b = fallback & -fallback
                fallback ^= b
                child = d | b
                if child not in seen:
                    pending.append(child)
                    seen.add(child)

    def profile(self, k=1):
        """Return I[order][group] for every order through k inclusive."""
        k = index(k)
        if not 0 <= k < self.n:
            raise ValueError("withdrawal order outside 0..n-1")
        totals = [[[] for _ in range(self.n)] for _ in range(k + 1)]
        for i in range(self.n):
            for j, weight in enumerate(self.weights):
                if j == 0:
                    continue
                by_depth = [[] for _ in range(k + 1)]
                for depth, low, high in self.intervals(i, j, k):
                    if high > low:
                        by_depth[depth].append((low, high))
                intervals = []
                for r in range(k + 1):
                    intervals.extend(by_depth[r])
                    totals[r][i].append(weight * union_length(intervals))
        return [[fsum(v) for v in row] for row in totals]

    def pairs(self):
        """Pair losses, signed interactions and bounds from orders zero and one."""
        p, q = self.profile(1)
        for i, h in combinations(range(self.n), 2):
            pair = (1 << i) | (1 << h)
            loss = self.loss(pair)
            yield dict(
                i=i,
                h=h,
                pair=pair,
                order0=p[i] + p[h],
                order1=q[i] + q[h],
                lower=max(p[i], p[h]),
                bound=min(p[i] + q[h], p[h] + q[i]),
                joint=loss,
                interaction=loss - (p[i] + p[h]),
            )


def profile(scores, n, k=1):
    return Archive(scores, n).profile(k)
