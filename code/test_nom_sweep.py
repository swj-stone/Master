"""Checks independent of the simulation reporting implementation."""

import csv
import json
import unittest

import nom_sweep as sim
import numpy as np
from scipy.stats import t


def read(name):
    with (sim.OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PairingTests(unittest.TestCase):
    def test_matched_permutation_innovations_and_noise(self):
        for seed in (894000, 894499):
            train, val, beta, _ = sim.ds.simulate_inputs(seed, 0.0)
            for rho in sim.RHO:
                x, v, b, cov = sim.ds.simulate_inputs(seed, rho)
                np.testing.assert_array_equal(beta, b)
                for i in range(2):
                    rows = slice(64 * i, 64 * (i + 1))
                    for new, base in (
                        ((x[0][rows], x[1][rows]), (train[0][rows], train[1][rows])),
                        (v[i], val[i]),
                    ):
                        z = np.linalg.solve(np.linalg.cholesky(cov), new[0].T)
                        np.testing.assert_allclose(z.T, base[0], atol=1e-13)
                        np.testing.assert_allclose(
                            new[1] - new[0] @ b[i],
                            base[1] - base[0] @ b[i],
                            atol=1e-13,
                        )

    def test_reject_wrong_frozen_menu(self):
        record = sim.select((0.3, 894000))
        record["menus"] = "corrupted"
        with self.assertRaisesRegex(ValueError, "lock replay"):
            sim.score(record)


@unittest.skipUnless((sim.OUT / "audit.json").exists(), "report pending")
class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = sim.locked()
        cls.data = {
            (float(r["rho"]), r["metric"], int(r["seed"])): r
            for r in read("costs.csv")
        }

    def test_coverage_and_tie_handling(self):
        self.assertEqual(len(self.records), 6000)
        self.assertEqual(len(self.data), 12000)
        audit = json.loads((sim.OUT / "audit.json").read_bytes())
        for name, expected in audit["outputs"].items():
            self.assertEqual(sim.ds.digest(sim.OUT / name), expected)
        for row in self.records:
            choice = row["choices"]
            self.assertEqual(set(choice), set(sim.METHODS))
            self.assertEqual(choice["uniform"], list(range(8)))
            for method in ("p0_banzhaf", "p0_p1"):
                self.assertTrue(set(choice[method]).issubset(choice["p0"]))
            for metric in ("L", "Rv"):
                r = self.data[row["rho"], metric, row["seed"]]
                for m, ids in choice.items():
                    total = sum(float(r["g" + str(i)]) for i in ids)
                    self.assertAlmostEqual(total / len(ids), float(r[m]), places=13)

    def test_seed_level_primary_and_secondary_intervals(self):
        def contrast(rho, metric, a, b):
            unit = [self.data[rho, metric, seed] for seed in range(894000, 894500)]
            return np.array([float(r[a]) - float(r[b]) for r in unit])

        primary, = read("primary.csv")
        secondary = read("contrasts.csv")
        self.assertEqual(len(secondary), 12 * 2 * len(sim.CONTRASTS))
        cutoff = t.ppf(0.975, 499)
        for row in [primary, *secondary]:
            x = contrast(float(row["rho"]), row["metric"], row["left"], row["right"])
            if row is primary:
                x -= contrast(0.0, "L", "p1", "p0")
            se = x.std(ddof=1) / np.sqrt(500)
            self.assertEqual(int(row["n"]), 500)
            self.assertAlmostEqual(float(row["delta"]), x.mean(), places=13)
            self.assertAlmostEqual(float(row["se"]), se, places=13)
            self.assertAlmostEqual(float(row["low"]), x.mean() - cutoff * se, places=13)
            self.assertAlmostEqual(float(row["high"]), x.mean() + cutoff * se, places=13)

