"""Checks of the two fixed cohorts and per-row scoring against scalar references."""

import json
import unittest

import numpy as np

from experiment.benchmarks.cohort_weights import memberships, score, simplex


def project_reference(row):
    """Bisect the mass constraint, independently of the sorted active set."""
    lo, hi = min(row) - 1, max(row)
    for _ in range(80):
        t = (lo + hi) / 2
        if sum(max(0, x - t) for x in row) > 1:
            lo = t
        else:
            hi = t
    return np.maximum(row - hi, 0)


class DispatchTests(unittest.TestCase):
    def test_simplex(self):
        rng = np.random.default_rng(73)
        for size in [2, 3, 10, 26]:
            a = np.vstack([np.zeros(size), np.eye(size), rng.normal(size=(40, size))])
            original = a.copy()
            actual = simplex(a)
            self.assertTrue((actual >= 0).all())
            np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-14)
            np.testing.assert_allclose(actual, [project_reference(r) for r in a], atol=1e-14)
            np.testing.assert_allclose(simplex(a+20), actual, atol=1e-14)
            np.testing.assert_array_equal(a, original)

    def test_membership_fixed_by_projection_and_id(self):
        z = np.arange(20) - 3
        ids = np.arange(20)[::-1] + 100
        lower, seed = memberships("wine", 3, "test", ids, z, 0.0)
        self.assertEqual(seed, [819227, 119, 105, 110, 101, 3, 1])
        np.testing.assert_array_equal(lower["pc"], np.arange(20) < 4)
        permuted = np.random.default_rng(seed).permutation(sorted(ids))
        self.assertEqual(set(ids[lower["random"]]), set(permuted[:4]))
        perm = np.random.default_rng(12).permutation(len(z))
        shuffled, _ = memberships("wine", 3, "test", ids[perm], z[perm], 0.0)
        for regime in lower:
            np.testing.assert_array_equal(lower[regime][perm], shuffled[regime])
        with self.assertRaisesRegex(ValueError, "empty PC cohort.*lower=20, upper=0"):
            memberships("wine", 3, "test", ids, z, 20)

    def test_no_target_dependent_membership_even_with_absent_classes(self):
        n = 12
        y = np.repeat([0, 1], 6)
        args = ("toy", 0, "validation", "binary", np.array([1, 0, 1]))
        arrays = (np.arange(n), np.arange(n), 5, lambda mask: np.zeros((n, 1)))
        scores, a = score(*args, y, *arrays)
        _, b = score(*args, np.arange(n) % 2, *arrays)
        self.assertEqual(a["pc"]["first"]["class_counts"], {"0": 6, "1": 0})
        self.assertEqual(scores["pc"]["first"], [1.0] * 256)
        self.assertEqual(scores["pc"]["second"], [0.0] * 256)
        for regime in ("pc", "random"):
            for side in ("first", "second"):
                self.assertEqual(a[regime][side]["id_sha256"], b[regime][side]["id_sha256"])

    def test_bounded_utility_tables(self):
        rng = np.random.default_rng(429)
        n = 17
        z = rng.normal(size=n)
        ids = rng.permutation(n)
        cut = 0.3
        a = np.flatnonzero(z <= cut)
        seed = [819227, *b"toy", 1, 0]
        randomized = np.random.default_rng(seed).permutation(n)[:len(a)]
        b = np.flatnonzero(np.isin(ids, randomized))
        for task, labels in [
            ("binary", [-5, 7]), ("multiclass", [-5, 3, 7]), ("regression", []),
        ]:
            with self.subTest(task=task):
                yfit = np.array(labels or [-1, 2, 3, 1])
                y = rng.choice(labels, n) if labels else rng.normal(size=n)
                width = 3 if task == "multiclass" else 1
                preds = rng.normal(size=(3, n, width))
                calls = []

                def predict(m):
                    calls.append(m)
                    return preds[m % 3]

                tables, meta = score("toy", 1, "validation", task, yfit, y, ids, z, cut, predict)
                json.dumps([tables, meta], allow_nan=False)
                self.assertEqual(calls, list(range(256)))
                self.assertEqual(meta["row_scores"], 256 * n)
                self.assertEqual(meta["cohort_means"], 4 * 256)
                utilities = []
                for pred in preds:
                    scores = []
                    for target, raw in zip(y, pred, strict=True):
                        if labels:
                            if len(labels) == 2:
                                p = min(max(raw[0], 0), 1)
                                q = np.array([1-p, p])
                            else:
                                q = project_reference(raw)
                            loss = sum((q - (np.array(labels) == target)) ** 2) / 2
                        else:
                            mean = sum(yfit) / len(yfit)
                            variance = sum((v-mean)**2 for v in yfit) / len(yfit)
                            loss = min(1, (target - raw[0])**2 / variance)
                        scores.append(1-loss)
                    utilities.append(scores)
                for regime, lower in (("pc", a), ("random", b)):
                    for side, ix in [("first", lower), ("second", np.setdiff1d(ids, lower))]:
                        expected = np.array(utilities)[:, ix].mean(axis=1)
                        np.testing.assert_allclose(tables[regime][side],
                                                   np.resize(expected, 256), atol=1e-14)
                        self.assertEqual(meta[regime][side]["n"], len(ix))
                        self.assertEqual(meta[regime][side]["weight_per_row"], 1 / len(ix))
                        if labels:
                            freqs = meta[regime][side]["class_frequencies"]
                            self.assertAlmostEqual(sum(freqs.values()), 1)


if __name__ == "__main__":
    unittest.main()
