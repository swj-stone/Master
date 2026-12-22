"""Check withdrawal indices by enumerating minimal blocking sets at each quota."""

from itertools import permutations, product
from random import Random
import unittest

from availability import Archive, profile
from fronts import hv


def blocking_profile(scores, n):
    """Integrate the discrete winner families without computing any envelopes."""
    result = [[0.0] * n for _ in range(n)]
    levels = sorted({0, 1} | {v for v in scores.values() if 0 < v < 1})
    for lo, q in zip(levels, levels[1:]):
        for j in range(n + 1):
            winners = [s for s, u in scores.items() if u >= q and s.bit_count() <= j]
            # Proper submasks precede their supersets in integer order. If there
            # are no winners, the unique minimal blocker is the empty set.
            blockers = []
            for b in range(1 << n):
                if any(b & c == c for c in blockers):
                    continue
                if all(b & s for s in winners):
                    blockers.append(b)
            for i in range(n):
                sizes = [c.bit_count() for c in blockers if c & (1 << i)]
                for k in range(min(sizes, default=n + 1) - 1, n):
                    result[k][i] += (q - lo) * (0.1 if j == n else 1 / n)
    return result


def loss(scores, n, deleted):
    survivors = {s: u for s, u in scores.items() if not s & deleted}
    return hv(scores, n) - hv(survivors, n)


class AvailabilityTests(unittest.TestCase):
    def check_game(self, scores, n):
        actual = profile(scores, n, n - 1)
        expected = blocking_profile(scores, n)
        for row, target in zip(actual, expected, strict=True):
            for value, truth in zip(row, target, strict=True):
                self.assertAlmostEqual(value, truth, places=12)

        # Check every deletion order and every prefix, including the final
        # singleton step when there is only one available group to begin with.
        losses = [loss(scores, n, d) for d in range(1 << n)]
        for i in range(n):
            self.assertAlmostEqual(actual[0][i], losses[1 << i], places=12)
        for order in permutations(range(n)):
            deleted, upper, lower = 0, 0.0, 0.0
            for k, i in enumerate(order):
                deleted |= 1 << i
                upper += actual[k][i]
                lower = max(lower, actual[0][i])
                self.assertLessEqual(lower, losses[deleted] + 1e-12)
                self.assertLessEqual(losses[deleted], upper + 1e-12)

    def test_every_binary_game_through_three_groups(self):
        for n in range(1, 4):
            for values in product([0, 1], repeat=1 << n):
                with self.subTest(n=n, values=values):
                    self.check_game(dict(enumerate(values)), n)

    def test_sparse_archives_ties_and_clipping(self):
        rng = Random(312)
        for n in (4, 5):
            for _ in range(20):
                scores = {
                    s: rng.choice([-0.1, 0.0, 0.1, 0.35, 0.65, 0.9, 1.3])
                    for s in range(1 << n)
                    if not s or rng.random() < 0.7
                }
                with self.subTest(scores=scores):
                    self.check_game(scores, n)

    def test_disjoint_quota_intervals(self):
        # For group 0 at j >= 2, loss occurs on (.4,.6] after losing
        # group 2, and on (.8,.9] after losing group 1.
        scores = {0: 0, 2: 0.4, 4: 0.8, 3: 0.6, 5: 0.9, 6: 1}
        p, q = profile(scores, 3)
        self.assertEqual(p[0], 0)
        self.assertAlmostEqual(q[0], (1 / 3 + 0.1) * 0.3)
        self.check_game(scores, 3)

    def test_interchangeable_and_jointly_required_groups(self):
        for scores, sign in (({0: 0, 1: 1, 2: 1}, 1), ({0: 0, 3: 1}, -1)):
            (pair,) = Archive(scores, 2).pairs()
            expected = 0.6 if sign == 1 else 0.1
            self.assertAlmostEqual(pair["joint"], expected)
            self.assertAlmostEqual(pair["interaction"], sign * expected)
            # Joint requirements make the certificate count shared loss twice.
            self.assertAlmostEqual(pair["bound"], 0.6 if sign == 1 else 0.2)
            self.assertAlmostEqual(pair["lower"], 0 if sign == 1 else expected)

    def test_equal_profiles_can_hide_different_dangerous_pairs(self):
        def game(left, right):
            return {s: int(bool(s & left and s & right)) for s in range(16)}

        ab_cd, ac_bd = game(3, 12), game(5, 10)
        self.assertEqual(profile(ab_cd, 4, 3), profile(ac_bd, 4, 3))
        self.assertAlmostEqual(loss(ab_cd, 4, 3), 0.6)
        self.assertAlmostEqual(loss(ac_bd, 4, 3), 0.0)

    def test_sharp_identification_interval_with_fixed_old_labels(self):
        for n in (4, 5, 6):
            full = (1 << n) - 1
            for h, z in product([0, 0.17, 0.5, 1], repeat=2):
                # Focal bit 1, other singletons 2 and 4. The (n-2)-set
                # omits bits 1 and 4, so even at n=4 it differs from {2,4}.
                scores = dict.fromkeys(range(1 << n), 0)
                scores.update({1: 1, full: 1, full ^ 5: h, 2: z, 4: z, 3: z, 5: z})
                for q in sorted({h, z, 1} - {0}):
                    labels = [
                        min(
                            int(scores[s | b] >= q) - int(scores[s] >= q)
                            for s in scores
                            if not s & b
                        )
                        for b in (1 << i for i in range(n))
                    ]
                    self.assertEqual(labels, [-int(q <= h)] + [-1] * (n - 1))
                target = max(h - z, 0) * (n - 3) / n
                target += (1 - max(h, z)) * (1 - 1 / n + 0.1)
                self.assertAlmostEqual(profile(scores, n, 0)[0][0], target)


if __name__ == "__main__":
    unittest.main()
