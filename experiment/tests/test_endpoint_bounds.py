"""Check the endpoint certificate independently of its vectorized implementation."""

from math import fsum
from random import Random
import unittest

from experiment.algorithms.endpoint_bounds import bounds
from experiment.algorithms.segment_regret import solve_segment


def reference(first, second, n, r):
    """Directly evaluate both endpoint-winner lines at every crossing."""
    masks = range(1 << n)
    actions = [d for d in masks if d.bit_count() == r]
    weights = [1 / n] * n + [0.1]
    models = {}
    payoffs = {}
    for d in actions:
        rows = []
        for j in range(n + 1):
            allowed = [s for s in masks if not s & d and s.bit_count() <= j]
            x = max(allowed, key=lambda m: (first[m], second[m]))
            y = max(allowed, key=lambda m: (second[m], first[m]))
            rows.append((x, y))
        models[d] = rows
        payoffs[d] = (
            fsum(w * first[x] for w, (x, _) in zip(weights, rows)),
            fsum(w * second[y] for w, (_, y) in zip(weights, rows)),
        )
    p0, p1 = map(max, zip(*payoffs.values()))
    result = {}
    for d, rows in models.items():
        candidates = {0.0, 1.0}
        for x, y in rows:
            a, b = first[x] - first[y], second[y] - second[x]
            if a + b > 0:
                candidates.add(a / (a + b))
        upper = 0.0
        for t in candidates:
            scores = [(1 - t) * x + t * y for x, y in zip(first, second)]
            reward = fsum(
                w * max(scores[x], scores[y]) for w, (x, y) in zip(weights, rows)
            )
            upper = max(upper, (1 - t) * p0 + t * p1 - reward)
        result[d] = max(p0 - payoffs[d][0], p1 - payoffs[d][1]), upper
    return result


class CertificateTests(unittest.TestCase):
    def test_reference_and_segment(self):
        rng = Random(31002)
        for n in range(1, 7):
            for r in range(n + 1):
                for _ in range(4):
                    left, right = (rng.choices(range(9), k=1 << n) for _ in range(2))
                    a, b = ([x / 8 for x in arr] for arr in (left, right))
                    check = reference(a, b, n, r)
                    actual = bounds(a, b, n, r)
                    opt = solve_segment(a, b, n, r)
                    self.assertEqual(set(check), set(actual))
                    for d, (lo, hi) in actual.items():
                        self.assertAlmostEqual(lo, check[d][0], places=12)
                        self.assertAlmostEqual(hi, check[d][1], places=12)
                        self.assertLessEqual(lo, opt["risks"][d] + 1e-12)
                        self.assertLessEqual(opt["risks"][d], hi + 1e-12)
                        self.assertLessEqual(hi - lo, ((n - 1) / n + 0.1) / 2 + 1e-12)

    def test_cross_ties_and_reversal(self):
        a = [0, 1, 1, 0, 0, 0, 0, 0]
        b = [0, 0, 1, 0, 1, 0, 0, 0]
        # Model 2 is optimal at both endpoints. Breaking ties by the other
        # endpoint makes the certificate exact for any action retaining it.
        actual = bounds(a, b, 3, 1)
        self.assertEqual(actual[4], (0, 0))
        self.assertEqual(actual[1], (0, 0))
        self.assertEqual(actual, bounds(b, a, 3, 1))
        self.assertTrue(all(lo == hi for lo, hi in bounds(a, a, 3, 1).values()))

    def test_sharp_single_deletion(self):
        k = 2 / 3 + 0.1
        for eps in (0.0, 1e-6, 0.05, 0.2):
            a = [0, 1, 0, 0, 1 - eps, 0, 0, 0]
            b = [0, 0, 1, 0, 1 - eps, 0, 0, 0]
            cert = bounds(a, b, 3, 1)
            opt = solve_segment(a, b, 3, 1)
            self.assertAlmostEqual(cert[4][0], 0.0)
            self.assertAlmostEqual(cert[4][1], k / 2)
            self.assertAlmostEqual(opt["value"], k * eps)
            self.assertAlmostEqual(opt["risks"][4], k * (0.5 - eps))
            if eps:
                self.assertEqual([d for d in cert if cert[d][0] == 0], [4])
                self.assertAlmostEqual(
                    opt["risks"][4] - opt["value"], k * (0.5 - 2 * eps)
                )

    def test_invalid(self):
        for a in ([0.0] * 3, [1.1] * 4, [float("nan")] * 4):
            with self.assertRaises(ValueError):
                bounds(a, [0.0] * 4, 2, 1)
        with self.assertRaises(ValueError):
            bounds([0.0] * 4, [0.0] * 4, 2, 3)


if __name__ == "__main__":
    unittest.main()
