"""Finite-panel component counts and sensitivity under utility perturbations."""

from math import comb, fsum
from random import Random
import unittest

from availability import profile


def component_limit(n, j, k):
    """Sharp count at budget j, including the regime j+k > n."""
    if j == 0:
        return 0
    r = min(n - 1, j - 1 + k)
    return sum(comb(r, d) for d in range(r - j + 1, k + 1))


def strata(scores, n, i, j):
    """Independently inspect every withdrawal set, even when redundant."""
    values = {s: min(1, max(u, 0)) for s, u in scores.items() if s.bit_count() <= j}
    maximum = [max(u for s, u in values.items() if not s & d) for d in range(1 << n)]
    bit = 1 << i
    intervals = [[] for _ in range(n)]
    for d in range(1 << n):
        lo, hi = maximum[d | bit], maximum[d]
        if lo < hi:
            intervals[d.bit_count()].append((lo, hi))
    seen = []
    for new in intervals:
        seen.extend(new)
        components = []
        for lo, hi in sorted(seen):
            if components and lo <= components[-1][1]:
                components[-1][1] = max(hi, components[-1][1])
            else:
                components.append([lo, hi])
        yield len(components), fsum(hi - lo for lo, hi in components)


def extremal_scores(n, k):
    """Simultaneously attain all size-specific bounds for the last group."""
    m = n - 1
    epsilon = 4 ** (-m - 1) / (m + 1)
    weights = [4 ** (-ell) for ell in range(1, m + 1)]
    scores = {}
    for s in range(1 << m):
        a = s.bit_count()
        premium = sum(weights[a + k :]) + (a + 1) * epsilon
        scores[s] = 0.25 + sum(w for b, w in enumerate(weights) if s & (1 << b))
        scores[s | (1 << m)] = scores[s] + premium
    return scores, epsilon / 4


class StabilityTests(unittest.TestCase):
    def test_sparse_perturbations_including_ties_and_clipping(self):
        rng = Random(451)
        for n in range(1, 6):
            for _ in range(12):
                scores = {
                    s: rng.randrange(-1, 10) / 8
                    for s in range(1 << n)
                    if not s or rng.random() < 0.7
                }
                scale = rng.choice([1e-6, 0.02, 0.3])
                changed = {s: u + rng.uniform(-scale, scale) for s, u in scores.items()}
                delta = max(abs(scores[s] - v) for s, v in changed.items())
                original = profile(scores, n, n - 1)
                perturbed = profile(changed, n, n - 1)
                for i in range(n):
                    bounds = [0.0] * n
                    for j in range(n + 1):
                        first = strata(scores, n, i, j)
                        second = strata(changed, n, i, j)
                        for k, ((c, x), (d, y)) in enumerate(
                            zip(first, second, strict=True)
                        ):
                            limit = component_limit(n, j, k)
                            self.assertLessEqual(max(c, d), limit)
                            self.assertLessEqual(limit, j**k)
                            bound = min(1.0, 2 * delta * limit)
                            self.assertLessEqual(abs(x - y), bound + 1e-12)
                            bounds[k] += (1 / n if j < n else 0.1) * bound
                    for k, bound in enumerate(bounds):
                        difference = abs(original[k][i] - perturbed[k][i])
                        self.assertLessEqual(difference, bound + 1e-12)

    def test_all_budgets_attain_the_sharp_constant_together(self):
        for n in range(1, 8):
            for k in range(n):
                with self.subTest(n=n, k=k):
                    i = n - 1
                    scores, delta = extremal_scores(n, k)
                    changed = {
                        s: u + (delta if s & (1 << i) else -delta)
                        for s, u in scores.items()
                    }
                    target = 0
                    for j in range(1, n + 1):
                        limit = component_limit(n, j, k)
                        c, x = list(strata(scores, n, i, j))[k]
                        d, y = list(strata(changed, n, i, j))[k]
                        self.assertEqual((c, d), (limit, limit))
                        self.assertAlmostEqual(y - x, 2 * limit * delta, places=12)
                        target += (1 / n if j < n else 0.1) * 2 * limit * delta
                    change = profile(changed, n, k)[k][i] - profile(scores, n, k)[k][i]
                    self.assertAlmostEqual(change, target, places=12)


if __name__ == "__main__":
    unittest.main()
