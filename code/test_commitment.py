"""Exhaustive checks of the commitment index against the completion definition."""

from itertools import permutations, product
import json
from pathlib import Path
from random import Random
import unittest

from commitment import assess, profile


class TestCommitments(unittest.TestCase):
    def test_every_order(self):
        rng = Random(20261220)
        for n in range(1, 7):
            for r in range(1, n + 1):
                risks = {
                    b: rng.randrange(10) for b in range(1 << n) if b.bit_count() == r
                }
                result = profile(risks, n, r)
                v = result["values"]
                p = result["power"]
                d = result["marginals"]
                for mask in v:
                    self.assertEqual(
                        v[mask], -min(c for b, c in risks.items() if b & mask == mask)
                    )
                for i in range(n):
                    for k in range(r):
                        self.assertEqual(
                            p[k][i],
                            min(
                                values[i]
                                for mask, values in d.items()
                                if i in values and mask.bit_count() == k
                            ),
                        )
                        self.assertLessEqual(p[k][i], p[k - 1][i] if k else 0)
                for order in permutations(range(n), r):
                    mask = 0
                    fee = 0
                    for i in order:
                        fee -= d[mask][i]
                        mask |= 1 << i
                    self.assertEqual(fee, risks[mask] - min(risks.values()))
                    self.assertLessEqual(
                        fee, -sum(p[k][i] for k, i in enumerate(order))
                    )
                    self.assertGreaterEqual(fee, -min(p[0][i] for i in order))

    def test_sharp_cost_family(self):
        """Theorems 2 and S1, including ties and nonzero intercept-only scores."""
        for n in (4, 5, 6):
            full = (1 << n) - 1
            weight = (n - 1) / n + 0.1
            for e, h, z in product((0, 0.3, 1), (0, 0.6, 1), (0, 0.4, 0.8, 1)):
                scores = [0.0] * (1 << n)
                scores[0] = e
                scores[1] = scores[full] = 1
                scores[full ^ 5] = h
                scores[2] = scores[4] = scores[3] = scores[5] = z
                # Binary games change only at the distinct positive score levels.
                for q in {1, e, h, z} - {0}:
                    labels = [
                        min(
                            int(scores[s | bit] >= q) - int(scores[s] >= q)
                            for s in range(1 << n)
                            if not s & bit
                        )
                        for bit in (1 << i for i in range(n))
                    ]
                    self.assertEqual(labels, [-int(q <= h)] + [-1] * (n - 1))
                for r in range(1, n + 1):
                    want = weight * (1 - max(e, z)) if r < n else 0
                    if r <= 2:
                        want -= (2 / n + 0.1) * max(0, h - max(e, z))
                    got = assess(scores, scores, r)["power"][0][0]
                    self.assertAlmostEqual(-got, want)

    def test_example(self):
        a = [0, 2 / 3, 0, 0, 0, 0, 1, 0]
        b = a.copy()
        b[4] = 1
        for mode in ("segment", "box"):
            result = assess(a, b, 1, mode)
            self.assertEqual(result["selected"], [1])
            for p, want in zip(result["power"][0], [0, -6 / 90, -16 / 90]):
                self.assertAlmostEqual(p, want)

    def test_archive_replay(self):
        root = Path(__file__).resolve().parents[1] / "analysis" / "regret"
        for f in sorted((root / "real").glob("*.json")):
            plan = json.loads((root / "segment_plans" / f.name).read_bytes())
            x = json.loads(f.read_bytes())
            for mode, key in (("segment", "segment"), ("box", "coupled")):
                out = assess(x["first"], x["second"], mode=mode)
                self.assertEqual(out["selected"], plan["chosen"][key])
                if mode == "box":
                    for i, (c0, c1) in enumerate(plan["costs"]):
                        self.assertAlmostEqual(c0, -out["power"][0][i])
                        self.assertAlmostEqual(c1, -out["power"][1][i])

    def test_validation(self):
        with self.assertRaises(ValueError):
            profile({1: 0, 7: 0}, 2, 1)
        with self.assertRaises(ValueError):
            assess([0, 1], [1, float("nan")], 1)
