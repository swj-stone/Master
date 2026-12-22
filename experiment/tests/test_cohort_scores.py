"""Independent checks of cohort scoring on small constructed arrays."""

import json
import unittest

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

from experiment.benchmarks.cohort_scores import _hard, _weighted_auc, score


class CohortScoreTests(unittest.TestCase):
    def test_weighted_concordance_ties_and_both_imbalance_directions(self):
        y = np.array([True, True] + [False] * 12)
        s = np.array([1., 3., 2., 3., 4., 5., 0.] * 2)
        w = np.array([
            np.ones(len(y)), np.arange(len(y)), np.where(s <= 1, 9., 1.)
        ])
        for pos in (y, ~y):
            expected = [roc_auc_score(pos, s, sample_weight=a) for a in w]
            np.testing.assert_allclose(_weighted_auc(pos, s, w), expected, atol=1e-14)
            np.testing.assert_allclose(_weighted_auc(pos, s * 0, w), 0.5)

    def test_odd_class_ties_use_row_id(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1])
        z = np.array([0, 0, 1, 1, 0, 0, 0])
        ids = np.array([10, 5, 4, 2, 13, 11, 12])
        first = _hard(y, z, ids, np.unique(y))
        self.assertEqual(ids[first].tolist(), [5, 11, 12])
        self.assertEqual(ids[~first].tolist(), [10, 4, 2, 13])
        with self.assertRaises(ValueError):
            _hard(y[:4], z[:4], ids[:4], np.unique(y))

    def test_all_tables_against_sklearn(self):
        for task, classes in (("binary", 2), ("multiclass", 3), ("regression", 0)):
            with self.subTest(task=task):
                self.check_tables(task, classes)

    def check_tables(self, task, classes):
        rng = np.random.default_rng(38)
        parts, z, p = {}, {}, {}
        for k, role in enumerate(("fit", "discovery", "gate", "test")):
            n = 15 + k
            y = np.arange(n) % classes if classes else rng.normal(size=n)
            parts[role] = (None, y, np.arange(n) + 20*k)
            z[role] = rng.integers(-2, 3, size=n)
            p[role] = rng.integers(-3, 4, size=(n, 3 if classes == 3 else 1)).astype(float)
        z["fit"][:] = 1
        calls = []

        def predictor(m):
            calls.append(m)
            return {key: a if m else 0*a for key, a in p.items() if key != "fit"}

        val, ext, meta = score(parts, z, task, predictor)
        self.assertEqual(calls, list(range(256)))
        self.assertEqual(ext["iid"]["first"], ext["iid"]["second"])
        self.assertEqual(meta["fit_median"], 1.0)
        json.dumps([val, ext, meta], allow_nan=False)
        for role, names, tables in [
            ("validation", ["discovery", "gate"], val),
            ("external", ["test"], ext),
        ]:
            y = np.concatenate([parts[k][1] for k in names])
            proj = np.concatenate([z[k] for k in names])
            pred = np.concatenate([p[k] for k in names])
            ix = np.arange(len(y))
            strata = [ix[y == c] for c in range(classes)] if classes else [ix]
            lower = np.zeros(len(y))
            for group in strata:
                order = sorted(group, key=lambda i: (proj[i], i))
                lower[order[:len(group)//2]] = 1
            level = np.where(proj <= 1, 9., 1.)
            iid = (ix < len(z[names[0]])).astype(float)
            for regime, pair in {
                "hard": (lower, 1-lower), "soft": (level, 10-level),
                "iid": (iid, 1-iid if role == "validation" else iid),
            }.items():
                for side, w in zip(("first", "second"), pair, strict=True):
                    record = meta[role][regime][side]
                    self.assertEqual(record["n"], np.count_nonzero(w))
                    self.assertAlmostEqual(record["ess"], w.sum() ** 2 / (w @ w))
                    self.assertAlmostEqual(record["projection_mean"], np.average(proj, weights=w))
                    actual = tables[regime][side]
                    self.assertEqual(len(actual), 256)
                    if classes:
                        labels = [1] if classes == 2 else range(classes)
                        target = np.mean([
                            roc_auc_score(y == c, pred[:, j], sample_weight=w)
                            for j, c in enumerate(labels)
                        ])
                        self.assertEqual(actual[0], 0.5)
                        for c in range(classes):
                            self.assertEqual(record["class_counts"][str(c)],
                                             np.count_nonzero(w[y == c]))
                    else:
                        target = r2_score(y, pred[:, 0], sample_weight=w)
                        self.assertEqual(record["class_counts"], {})
                    np.testing.assert_allclose(actual[1:], target, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
