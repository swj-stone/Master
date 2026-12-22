"""Partition and leakage checks for the experimental panels."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiment.benchmarks import panels


class PanelTests(unittest.TestCase):
    def test_duplicate_groups_never_split(self):
        # Include signed zero and two identical vectors with different labels.
        values = np.repeat(np.arange(40, dtype=float), 2)
        values[1] = -0.0
        X = pd.DataFrame({"x": values})
        y = values.astype(int) % 2
        mixed = y.copy()
        mixed[0] = 1
        for target, regression in [(y, False), (mixed, False), (values, True)]:
            folds = panels._folds(X, target, regression)
            np.testing.assert_array_equal(folds, panels._folds(X, target, regression))
            np.testing.assert_array_equal(np.unique(folds), np.arange(5))
            np.testing.assert_array_equal(folds[::2], folds[1::2])
            if not regression:
                for k in range(5):
                    self.assertEqual(set(target[folds == k]), {0, 1})

    def test_only_fit_controls_screening_and_scaling(self):
        rng = np.random.default_rng(5)
        y = np.tile([0, 1], 50)
        folds = np.arange(len(y)) % 5
        X = pd.DataFrame({
            "noise": rng.normal(size=len(y)),
            "a": y + rng.normal(scale=0.05, size=len(y)),
            "constant": np.zeros(len(y)),
            "b": y + rng.normal(scale=0.01, size=len(y)),
        })
        parts, groups, labels = panels.prepare("spambase", X, y, folds, 4, 2)
        self.assertEqual(groups, [[0], [1]])
        self.assertEqual(labels, ["a", "b"])
        roles = {"test": [4], "gate": [0], "discovery": [1], "fit": [2, 3]}
        self.assertEqual(parts.keys(), roles.keys())
        for role, f in roles.items():
            a, b, ix = parts[role]
            self.assertEqual(a.dtype, np.float64)
            np.testing.assert_array_equal(ix, np.flatnonzero(np.isin(folds, f)))
            np.testing.assert_array_equal(y[ix], b)
        fit = parts["fit"][0]
        np.testing.assert_allclose(fit.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(fit.std(axis=0), 1)
        outside = ~np.isin(folds, roles["fit"])
        X.loc[outside, "constant"] = 1000 * y[outside]
        X.loc[outside, ["a", "b"]] = 1000.0
        y[outside] = 1 - y[outside]
        again, groups2, labels2 = panels.prepare("spambase", X, y, folds, 4, 2)
        self.assertEqual((groups2, labels2), (groups, labels))
        np.testing.assert_array_equal(again["fit"][0], fit)
        self.assertGreater(again["test"][0].min(), 100)

    @unittest.skipUnless(
        (panels.ROOT / "data/raw/abalone.csv").is_file(),
        "The Abalone integration test requires the local dataset.",
    )
    def test_abalone_grouped_one_hot_and_role_rotation(self):
        X, y, folds = panels.load_data("abalone")
        self.assertNotIn("Rings", X)
        held_out = []
        for fold in range(5):
            parts, groups, labels = panels.prepare("abalone", X, y, folds, fold, 8)
            self.assertEqual(labels, list(X.columns))
            self.assertEqual(groups[labels.index("Sex")], [0, 1, 2])
            self.assertEqual(sum(groups, []), list(range(10)))
            self.assertEqual(parts["fit"][0].shape[1], 10)
            held_out.extend(parts["test"][2])
        self.assertEqual(sorted(held_out), list(range(len(y))))

    def test_snapshot_rejected_before_parsing(self):
        with self.assertRaises(ValueError):
            panels.load_data("crimedata")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "configs").mkdir()
            (root / "data/raw").mkdir(parents=True)
            config = Path("configs/abalone.yaml")
            (root / config).write_bytes((panels.ROOT / config).read_bytes())
            (root / "data/raw/abalone.csv").write_bytes(b"invalid data")
            with patch.object(panels, "ROOT", root), patch.object(panels.pd, "read_csv") as read:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    panels.load_data("abalone")
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
