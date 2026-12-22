"""Independent crossing enumeration for the common-segment solver."""

from fractions import Fraction
from itertools import combinations
from random import Random
import unittest

from experiment.algorithms.segment_regret import solve_segment


def crossings(a, b):
    """All scores are integer eighths. Enumerate even irrelevant crossings."""
    points = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(len(a)), 2):
        x, y = a[i] - a[j], b[i] - b[j]
        if x * y < 0:
            points.add(Fraction(x, x - y))
    return points


def areas(a, b, n, actions, t):
    """Direct integer integration over the original n+1 budgets."""
    p, q = t.numerator, t.denominator
    scores = [(q - p) * x + p * y for x, y in zip(a, b, strict=True)]
    result = {}
    for d in actions:
        total = 0
        for j in range(n + 1):
            height = max(
                u for m, u in enumerate(scores) if not (m & d) and m.bit_count() <= j
            )
            total += (10 if j < n else n) * height
        result[d] = Fraction(total, 80 * n * q)
    return result


class SegmentTests(unittest.TestCase):
    def check_case(self, a, b, n, r):
        actions = [d for d in range(1 << n) if d.bit_count() == r]
        expected = dict.fromkeys(actions, 0)
        for t in crossings(a, b):
            values = areas(a, b, n, actions, t)
            best = max(values.values())
            for d in actions:
                expected[d] = max(expected[d], best - values[d])
        result = solve_segment([x / 8 for x in a], [y / 8 for y in b], n, r)
        optimum = min(expected.values())
        self.assertAlmostEqual(result["value"], float(optimum), places=12)
        self.assertEqual(
            result["selected"], [d for d in actions if expected[d] == optimum]
        )
        self.assertCountEqual(result["risks"], actions)
        for d in actions:
            self.assertAlmostEqual(result["risks"][d], float(expected[d]), places=12)
            witness = result["witnesses"][d]
            self.assertTrue(0 <= witness <= 1)
            values = areas(a, b, n, actions, Fraction(witness))
            realized = float(max(values.values()) - values[d])
            self.assertAlmostEqual(realized, float(expected[d]), places=12)

    def test_all_crossings_vs_upper_hulls(self):
        rng = Random(23011)
        for n in range(1, 6):
            for r in range(n + 1):
                for _ in range(5):
                    a, b = (rng.choices(range(9), k=1 << n) for _ in range(2))
                    self.check_case(a, b, n, r)

    def test_endpoints_alone_select_the_wrong_pair(self):
        # Three singletons can be useful. Every model containing the
        # fourth group has zero utility. Two groups must be deleted.
        a, b = [0.0] * 16, [0.0] * 16
        a[1], b[2], a[4], b[4] = 1.0, 1.0, 0.8, 0.8
        result = solve_segment(a, b, 4, 2)
        # Deleting {4,8} gives zero regret at both ends and loses at t=.5.
        self.assertEqual(result["witnesses"][12], 0.5)
        self.assertEqual(result["knots"][12], 1)
        self.assertAlmostEqual(result["risks"][12], 0.3 * 0.85)
        self.assertEqual(result["selected"], [3, 9, 10])

    def test_endpoints_swap_and_exact_repeated_lines(self):
        rng = Random(401)
        a = [rng.random() for _ in range(256)]
        b = [rng.random() for _ in range(256)]
        left = solve_segment(a, b)
        right = solve_segment(b, a)
        self.assertEqual(left["selected"], right["selected"])
        for d, value in left["risks"].items():
            self.assertAlmostEqual(value, right["risks"][d], places=12)
        constant = solve_segment(a, a)
        self.assertEqual(set(constant["knots"].values()), {0})
        self.assertEqual(set(constant["witnesses"].values()), {0.0})
        self.assertEqual(constant["value"], 0.0)

    def test_plateaus_and_ties(self):
        result = solve_segment([1.0] * 8, [0.0] * 8, 3, 1)
        self.assertEqual(result["selected"], [1, 2, 4])
        self.assertEqual(set(result["knots"].values()), {0})
        a = [0, 1, 1 - 5e-13, 0]
        self.assertEqual(solve_segment(a, a, 2, 1)["selected"], [1, 2])

    def test_invalid_input(self):
        scores = [0.0] * 8
        for sample in (scores[1:], [-0.1] * 8, [1.01] * 8, [float("nan")] * 8):
            with self.assertRaises(ValueError):
                solve_segment(scores, sample, 3)
        for n, r in ((3, -1), (3, 4), (0, 0)):
            with self.assertRaises(ValueError):
                solve_segment(scores, scores, n, r)


if __name__ == "__main__":
    unittest.main()
