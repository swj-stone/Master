"""Checks for the subset search and its hypervolume endpoint."""

from itertools import combinations
from math import nan
import unittest

from experiment.algorithms.pareto import completion, front, hv


class FrontTests(unittest.TestCase):
    def test_ties_empty_subset_and_clipping(self):
        scores = {4: 1.4, 3: 2.0, 2: 1.0, 1: -0.2, 0: -1.0}
        self.assertEqual(front(scores, 3), [0, 2])
        self.assertEqual(front(dict(reversed(scores.items())), 3), [0, 2])
        self.assertAlmostEqual(hv(scores, 3), 1.1 * 0.1 + (1.1 - 1 / 3))
        self.assertEqual(front({}, 3), [])
        self.assertEqual(hv({}, 3), 0.0)
        self.assertAlmostEqual(hv({3: 0.8}, 8), (1.1 - 2 / 8) * 0.9)

    def test_exact_opportunity_loss_despite_preserving_full_utility(self):
        # Only feature 1 crosses down at quota .76, on {2,3} -> {1,2,3}.
        scores = dict.fromkeys(range(16), 0.65)
        scores.update(
            {
                0: 0.50,
                1: 0.75,
                2: 0.60,
                4: 0.60,
                8: 0.60,
                6: 0.81,
                7: 0.74,
                14: 0.80,
                15: 0.80,
            }
        )
        drops = [
            (m, b)
            for m in scores
            for b in (1, 2, 4, 8)
            if scores[m] >= 0.76 > scores[m | b]
        ]
        self.assertEqual(drops, [(6, 1)])
        self.assertEqual(scores[14], scores[15])
        kept = {m: v for m, v in scores.items() if not m & 1}
        self.assertEqual(front(scores, 4), [0, 1, 6])
        self.assertEqual(front(kept, 4), [0, 2, 6])
        self.assertAlmostEqual(hv(scores, 4) - hv(kept, 4), 0.0375)

    def test_against_direct_union_integral(self):
        # Direct integration across fixed intervals between successive sizes.
        for masks in combinations(range(8), 4):
            scores = {m: (m * 5 % 7 - 1) / 4 for m in masks}
            expected = 0.0
            for k in range(4):
                height = max(
                    (
                        0.1 + min(1.0, max(0.0, v))
                        for m, v in scores.items()
                        if m.bit_count() <= k
                    ),
                    default=0.0,
                )
                expected += height * (1 / 3 if k < 3 else 0.1)
            self.assertAlmostEqual(hv(scores, 3), expected)

    def test_invalid_inputs(self):
        for scores, n in (({8: 0.1}, 3), ({-1: 0.1}, 3), ({1: nan}, 1), ({}, 0)):
            with self.assertRaises(ValueError):
                front(scores, n)


class CompletionTests(unittest.TestCase):
    def test_all_prefix_evaluations_count_including_infeasible_ones(self):
        prefix = {15: 0.96, 1: 0.86, 0: 0.5}
        calls = []

        def query(mask):
            calls.append(mask)
            return 0.6

        result = completion(prefix, 10, 4, 12, query, 42)
        self.assertCountEqual(calls, [2, 8, 10])
        self.assertEqual(result, {**prefix, 2: 0.6, 8: 0.6, 10: 0.6})
        self.assertEqual(front(result, 4), [0, 1, 15])
        self.assertEqual(len(prefix), 3)

    def test_large_dimension_and_determinism(self):
        allowed = (1 << 100) - 2
        prefix = {0: 0.5, 1: 0.6, allowed: 0.9}
        calls = []

        def query(mask):
            self.assertEqual(mask & ~allowed, 0)
            self.assertNotIn(mask, prefix)
            calls.append(mask)
            return 0.51 + mask.bit_count() / 300

        result = completion(prefix, allowed, 100, 802, query, 25)
        self.assertEqual(len(result), 802)
        self.assertEqual(len(calls), 799)
        self.assertEqual(len(set(calls)), 799)
        original = calls.copy()
        calls.clear()
        repeat = completion(
            dict(reversed(prefix.items())), allowed, 100, 802, query, 25
        )
        self.assertEqual(calls, original)
        self.assertEqual(repeat, result)

    def test_budgets_and_exhaustion(self):
        for allowed in (0, 3, 10, 127, 255):
            for budget in (0, 1, 2, 17, 256, 802):
                scores = completion({}, allowed, 8, budget, lambda m: float(m), 1)
                self.assertEqual(len(scores), min(1 << allowed.bit_count(), budget))
                self.assertTrue(all((m & ~allowed) == 0 for m in scores))
                self.assertTrue(all(v == m for m, v in scores.items()))
        prefix = {1: 0.3}
        self.assertEqual(completion(prefix, 0, 1, 1, self.fail, 0), prefix)
        with self.assertRaises(ValueError):
            completion(prefix, 0, 1, 0, self.fail, 0)
        with self.assertRaises(ValueError):
            completion({}, 4, 2, 2, self.fail, 0)
        with self.assertRaises(ValueError):
            completion({}, 1, 1, 1, lambda m: nan, 0)


if __name__ == "__main__":
    unittest.main()
