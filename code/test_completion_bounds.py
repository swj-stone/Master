"""Exhaustive completion checks against the threshold-game definition."""

from itertools import product
from math import inf, nan
import unittest

from completion_bounds import score_bounds


def direct_profile(values, n):
    """Evaluate binary winner events at every level in the full score table."""
    levels = sorted({0, 1} | {v for v in values if 0 < v < 1})
    result = [[0.0] * n for _ in range(n)]
    for previous, q in zip(levels, levels[1:]):
        for j in range(1, n + 1):
            wins = [s for s, u in enumerate(values) if u >= q and s.bit_count() <= j]
            active = [any(not d & s for s in wins) for d in range(1 << n)]
            for i in range(n):
                depth = min(
                    (
                        d.bit_count()
                        for d in range(1 << n)
                        if active[d] and not active[d | (1 << i)]
                    ),
                    default=n,
                )
                for k in range(depth, n):
                    result[k][i] += (q - previous) * (1 / n if j < n else 0.1)
    return result


class CompletionBoundsTests(unittest.TestCase):
    def test_every_observation_pattern_on_three_groups(self):
        # Every nonempty subset may be observed, missing and filled with 0,
        # or missing and filled with 1. Ties and clipping occur among observations.
        n = 3
        table = (0.25, 0.5, 0.75, 1.2, -0.1, 0.75, 0.4, 0.0)
        for pattern in range(1 << 7):
            archive = {
                s: u for s, u in enumerate(table) if s == 0 or pattern & (1 << (s - 1))
            }
            holes = sorted(set(range(1 << n)) - archive.keys())
            profiles = []
            for fill in product([0, 1], repeat=len(holes)):
                values = list(table)
                for s, u in zip(holes, fill, strict=True):
                    values[s] = u
                profiles.append(direct_profile(values, n))
            for i, k in product(range(n), repeat=2):
                with self.subTest(pattern=pattern, i=i, k=k):
                    candidates = [p[k][i] for p in profiles]
                    low, high = score_bounds(archive, n, i, k)
                    self.assertAlmostEqual(low, min(candidates), places=12)
                    self.assertAlmostEqual(high, max(candidates), places=12)

    def test_sparse_hundred_groups_and_high_bit(self):
        # The focal singleton is measured. Missing pairs first allow a
        # perfect focal model at j=2. One unseen alternative suffices for 0.
        archive = {0: 0.2, 1 << 99: 0.8}
        low, high = score_bounds(archive, 100, 99)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.6 / 100 + 0.8 * (98 / 100 + 0.1))

    def test_one_group_last_budget_only(self):
        low, high = score_bounds({0: 0.4}, 1, 0)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.06)
        low, high = score_bounds({0: 0.4, 1: 0.7}, 1, 0)
        self.assertAlmostEqual(low, 0.03)
        self.assertEqual(low, high)

    def test_invalid_inputs(self):
        for archive in ({}, {1: 0}, {0: nan}, {0: inf}, {0: 1, 4: 0}, {0: 1, -1: 0}):
            with self.assertRaises(ValueError):
                score_bounds(archive, 2, 0)
        for n, i, k in ((0, 0, 0), (2, -1, 0), (2, 2, 0), (2, 0, -1), (2, 0, 2)):
            with self.assertRaises(ValueError):
                score_bounds({0: 1}, n, i, k)


if __name__ == "__main__":
    unittest.main()
