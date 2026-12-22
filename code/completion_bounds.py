"""Sharp bounds on availability MinPI from an incomplete utility archive."""

from itertools import combinations
from math import comb, fsum, isfinite
from operator import index

from availability import union_length


def score_bounds(scores, n, i, k=0):
    """Return the minimum and maximum order-k score of group i over completions.

    The scored archive must include the empty model. Unmeasured utilities may
    take any value in [0, 1]. Both endpoints are attained, for this group, by
    completing every missing model containing i with one constant (0 or 1)
    and every other missing model with its complement.

    Enumerate withdrawal sets through size k. For each, scan the measured masks
    once and count unseen feasible masks by size without generating them.
    """
    n, i, k = index(n), index(i), index(k)
    if not (0 <= i < n and 0 <= k < n and 0 in scores):
        raise ValueError("need a valid group, order and scored empty model")
    bit = 1 << i
    observed = []
    for mask, value in scores.items():
        mask = index(mask)
        if not 0 <= mask < 1 << n or not isfinite(value):
            raise ValueError("invalid mask or nonfinite utility")
        observed.append(
            (mask, mask.bit_count(), bool(mask & bit), min(1.0, max(0.0, float(value))))
        )

    others = [1 << a for a in range(n) if a != i]
    lower = [[] for _ in range(n + 1)]
    upper = [[] for _ in range(n + 1)]
    for d in range(k + 1):
        # At exact size j, there are ways[j] masks without i and
        # ways[j-1] with i, given d withdrawals of other groups.
        ways = [comb(n - 1 - d, j) for j in range(n + 1)]
        for removed in combinations(others, d):
            deleted = sum(removed)
            counts = [[0] * (n + 1) for _ in range(2)]
            best = [[0.0] * (n + 1) for _ in range(2)]
            for mask, size, has_i, value in observed:
                if not mask & deleted:
                    counts[has_i][size] += 1
                    best[has_i][size] = max(best[has_i][size], value)

            x, y = 0.0, best[0][0]
            missing_with = missing_without = False
            for j in range(1, n + 1):
                x = max(x, best[1][j])
                y = max(y, best[0][j])
                missing_with |= counts[1][j] < ways[j - 1]
                missing_without |= counts[0][j] < ways[j]
                # At the lower extreme any missing replacement wins every
                # quota. At the upper extreme a missing i-model does so.
                if not missing_without and x > y:
                    lower[j].append((y, x))
                high = 1.0 if missing_with else x
                if high > y:
                    upper[j].append((y, high))

    def integrate(intervals):
        return fsum(
            (1 / n if j < n else 0.1) * union_length(intervals[j])
            for j in range(1, n + 1)
        )

    return integrate(lower), integrate(upper)
