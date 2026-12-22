"""Independent formula and evidence checks for the Gaussian backup study."""

import csv
from hashlib import sha256
import json
from math import sqrt
from statistics import fmean
import unittest

import dispatch_sim as ds
import numpy as np


class DispatchSimTests(unittest.TestCase):
    def test_opposite_optimal_completions(self):
        # Every group admits at least one zero-cost completion, but certain
        # forced pairs face high costs. Minimize the worst predecessor first.
        risks = dict.fromkeys(ds.PAIRS, 0.0)
        risks.update({3: 0.6, 12: 0.4, 48: 0.3, 192: 0.2})
        profile = ds.conditional(risks)
        self.assertEqual(profile["p0"], [0.0] * 8)
        self.assertEqual(profile["p1"], [0.6, 0.6, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2])
        self.assertEqual(ds.selected(profile["p1"]), [6, 7])
        self.assertAlmostEqual(fmean(profile["p1"]), 0.375)
        self.assertAlmostEqual(profile["mean"][3], 0.4 / 7)

    def test_translation_and_error_oscillation(self):
        costs = {d: d / 256 for d in ds.PAIRS}
        shifted = {d: v + 0.125 for d, v in costs.items()}
        winners = ds.selected(ds.conditional(costs)["p1"])
        self.assertEqual(ds.stability(costs, shifted, winners), (0, 0, 0))
        changed = {d: v + (d % 4) / 32 for d, v in shifted.items()}
        span, err, extra = ds.stability(costs, changed, winners)
        self.assertAlmostEqual(span, 3 / 32)
        self.assertLessEqual(err, span)
        self.assertLessEqual(extra, 2 * span)

    def test_tied_tables_and_singleton_criterion(self):
        result = ds.validation_rule([0.0] * 256, [1.0] * 256)
        for rule in ds.METHODS:
            self.assertEqual(result["nominees"][rule], list(ds.GROUPS))
        self.assertEqual(ds.selected([0, 0.5e-12, 1.1e-12]), [0, 1])

    def test_population_zero_and_true_slopes(self):
        for seed, rho in ((812000, 0.0), (813000, 0.95)):
            _, _, beta, cov = ds.simulate_inputs(seed, rho)
            weights = np.vstack([np.zeros(8), beta])
            pop = ds.population(weights, beta, cov)
            np.testing.assert_array_equal(pop[:, 0], [0, 0])
            self.assertAlmostEqual(pop[0, 1], 1 - 1 / 2.875)
            self.assertAlmostEqual(pop[1, 2], 1 - 1 / 2.875)
            # Reversal changes four active slopes by +/- .25 and +/- .75.
            self.assertAlmostEqual(pop[0, 2], 1 - 2.25 / 2.875)
            self.assertAlmostEqual(pop[1, 1], pop[0, 2])

    @unittest.skipUnless((ds.OUT / "audit.json").exists(), "report not generated yet")
    def test_hashed_evidence_and_paired_aggregation(self):
        lock = ds.locked()
        audit = json.loads((ds.OUT / "audit.json").read_bytes())
        self.assertEqual(len(lock), 1000)
        for name, expected in audit["outputs"].items():
            self.assertEqual(sha256((ds.OUT / name).read_bytes()).hexdigest(), expected)
        with (ds.OUT / "folds.csv").open(newline="", encoding="utf-8") as f:
            by_seed = {(int(r["seed"]), r["method"]): r for r in csv.DictReader(f)}
        self.assertEqual(len(by_seed), 7000)
        with (ds.OUT / "contrasts.csv").open(newline="", encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        self.assertEqual(sum(int(r["primary"]) for r in results), 1)
        for row in results:
            key, method = row["metric"], row["method"]
            first = ds.DESIGNS[row["design"]][0]
            diff = np.array(
                [
                    float(by_seed[s, "p1"][key]) - float(by_seed[s, method][key])
                    for s in range(first, first + 500)
                ]
            )
            self.assertAlmostEqual(float(row["delta"]), np.mean(diff), places=12)
            self.assertAlmostEqual(
                float(row["se"]), np.std(diff, ddof=1) / sqrt(500), places=12
            )
            mean = np.mean(diff)
            self.assertLessEqual(float(row["low"]) - 1e-12, mean)
            self.assertGreaterEqual(float(row["high"]) + 1e-12, mean)


if __name__ == "__main__":
    unittest.main()
