"""Check box regret by enumerating vertices of all score-order regions."""

from itertools import product
from math import fsum
from random import Random
import unittest

from experiment.algorithms.box_regret import Comparison, pair_regret, solve
from experiment.algorithms.envelope_gap import gap


def contributions(scores, n, deleted):
    feasible = [(s.bit_count(), u) for s, u in scores.items() if not s & deleted]
    return [
        (1 / n if j < n else 0.1) * max(u for size, u in feasible if size <= j)
        for j in range(n + 1)
    ]


def area(scores, n, deleted):
    """Direct objective, using a single score table across all budgets."""
    return fsum(contributions(scores, n, deleted))


def exhaustive(box, n, actions):
    """On each weak ordering of scores the objective is affine.

    At a vertex of such a region every tied block touches a box endpoint,
    since otherwise that block could move slightly in both directions.
    Thus every coordinate may take *any* endpoint within its interval.
    """
    levels = sorted({t for bounds in box.values() for t in bounds})
    domains = [[t for t in levels if lo <= t <= hi] for lo, hi in box.values()]
    best = {(b, c): float("-inf") for b in actions for c in actions}
    by_layer = {pair: [float("-inf")] * (n + 1) for pair in best}
    for point in product(*domains):
        scores = dict(zip(box, point, strict=True))
        layers = {d: contributions(scores, n, d) for d in actions}
        result = {d: fsum(layers[d]) for d in actions}
        for b, c in best:
            best[b, c] = max(best[b, c], result[c] - result[b])
            row = by_layer[b, c]
            for j in range(n + 1):
                row[j] = max(row[j], layers[c][j] - layers[b][j])
    return best, {pair: fsum(row) for pair, row in by_layer.items()}


class BoxRegretTests(unittest.TestCase):
    def check_pair(self, box, n, b, c, expected):
        value, witness = pair_regret(box, n, b, c, witness=True)
        self.assertAlmostEqual(value, expected, places=12)
        self.assertAlmostEqual(pair_regret(box, n, b, c), expected, places=12)
        self.assertEqual(set(witness), set(box))
        for mask, (lo, hi) in box.items():
            self.assertLessEqual(lo, witness[mask])
            self.assertLessEqual(witness[mask], hi)
        attained = area(witness, n, c) - area(witness, n, b)
        self.assertAlmostEqual(attained, expected, places=12)
        return witness

    def check_decision(self, box, n, r):
        actions = [b for b in range(1 << n) if b.bit_count() == r]
        expected, by_size = exhaustive(box, n, actions)
        cache = Comparison(box, n)
        for (b, c), value in expected.items():
            self.check_pair(box, n, b, c, value)
            # Also exercise the linear kernel on comparisons pruned by solve.
            layers = cache.layers(b, c)
            self.assertAlmostEqual(gap(*layers, cache.w), value, places=12)
            lower, upper = cache.bounds(b, c, layers)
            self.assertLessEqual(lower, value + 1e-12)
            self.assertAlmostEqual(upper, by_size[b, c], places=12)
        risks = {b: max(expected[b, c] for c in actions) for b in actions}
        relaxed = {b: max(by_size[b, c] for c in actions) for b in actions}
        optimum = min(risks.values())
        selected = [b for b in actions if risks[b] <= optimum + 1e-12]
        other = [b for b in actions if relaxed[b] <= min(relaxed.values()) + 1e-12]
        for archive, engine in product(
            (box, dict(reversed(box.items()))), ("dp", "linear")
        ):
            result = solve(archive, n, r, engine=engine)
            self.assertAlmostEqual(result["value"], optimum, places=12)
            self.assertCountEqual(result["selected"], selected)
            self.assertCountEqual(result["relaxed_selected"], other)
            self.assertEqual(set(result["risks"]), set(actions))
            for b in actions:
                self.assertAlmostEqual(result["risks"][b], risks[b], places=12)
                self.assertAlmostEqual(result["relaxed"][b], relaxed[b], places=12)
                rival = result["rivals"][b]
                self.assertAlmostEqual(expected[b, rival], risks[b], places=12)

    def test_shared_score_needs_an_interior_breakpoint(self):
        # At size 1, the common model 4 can catch up to 2. At sizes 2 and
        # 3, any further increase reduces the lead of competing model 5.
        box = {0: (0, 0), 2: (0.5, 0.5), 4: (0, 1), 5: (1, 1)}
        value = (1 / 3 + 0.1) * 0.5
        witness = self.check_pair(box, 3, 1, 2, value)
        self.assertAlmostEqual(witness[4], 0.5)
        for end in (0, 1):
            vertex = {**witness, 4: end}
            self.assertLess(area(vertex, 3, 2) - area(vertex, 3, 1), value)
        # Reversing the roles would permit a gain of .5/3 if z could be
        # set to zero at size 1 and to one later. The linked optimum is 0.
        self.check_pair(box, 3, 2, 1, 0.0)
        self.check_decision(box, 3, 1)

    def test_signed_pair_value_and_zero_regret_self_comparison(self):
        box = {0: (0, 0.1), 1: (0.7, 1), 2: (0.2, 0.4)}
        self.check_pair(box, 2, 2, 1, -(0.7 - 0.4) * 0.6)
        self.check_decision(box, 2, 1)

    def test_degenerate_and_shared_archives(self):
        for box in (
            {0: (0, 1)},
            {s: (0, 1) for s in range(8)},
            {s: ((s % 3) / 2,) * 2 for s in range(8)},
            {0: (0, 0.6), 1: (0.2, 0.9), 2: (0.1, 0.3), 3: (0.5, 1)},
        ):
            self.check_decision(box, 3, 2)
        for r in (0, 3):
            self.check_decision({0: (0.1, 0.4), 7: (0.2, 1)}, 3, r)

    def test_tie_tolerance(self):
        box = {0: (0, 0), 1: (1, 1), 2: (1 - 5e-13,) * 2}
        self.check_decision(box, 2, 1)
        self.assertCountEqual(solve(box, 2, 1)["selected"], [1, 2])

    def test_dense_archive_with_multiple_shared_layers(self):
        rng = Random(982)
        box = {s: (rng.choice([0, 0.2, 0.6, 0.8]),) * 2 for s in range(64)}
        box.update({0: (0.0, 0.2), 1: (0.0, 1.0), 3: (0.2, 1.0), 7: (0.6, 1.0)})
        self.check_decision(box, 6, 2)

    def test_sparse_random_boxes_against_all_crossings(self):
        rng = Random(17631)
        grid = [0, 0.13, 0.4, 0.76, 1]
        for n, r in ((2, 1), (3, 1), (4, 2), (5, 2)):
            for trial in range(5):
                masks = [0] + rng.sample(range(1, 1 << n), min(5, (1 << n) - 1))
                box = {s: tuple(sorted(rng.choices(grid, k=2))) for s in masks}
                with self.subTest(n=n, r=r, trial=trial):
                    self.check_decision(box, n, r)


if __name__ == "__main__":
    unittest.main()
