"""Subset scores with fit-only sufficient statistics and a fixed tree sensitivity."""

import numpy as np
from scipy.linalg import solve
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def auc(y, score):
    """Pair concordance with half credit for ties. Sort the smaller class."""
    a, b = score[y], score[~y]
    if min(len(a), len(b)) == 0:
        raise ValueError("both classes required")
    if len(a) < len(b):
        a, b = -b, -a
    b.sort()
    wins = b.searchsorted(a, "left").sum() + b.searchsorted(a, "right").sum()
    return float(wins / (2 * len(a) * len(b)))


class Utility:
    def __init__(self, parts, groups, task, learner):
        self.parts = parts
        self.groups = groups
        self.task = task
        self.learner = learner
        self.cache = {}
        x, y, _ = parts["fit"]
        if task == "regression":
            target = y[:, None].astype(float)
        else:
            classes = np.unique(y)
            self.labels = classes[1:] if task == "binary" else classes
            target = (y[:, None] == self.labels).astype(float)
        self.center = x.mean(axis=0)
        self.baseline = target.mean(axis=0)
        if learner == "ridge":
            design = x - self.center
            self.gram = design.T @ design + np.eye(x.shape[1])
            self.cross = design.T @ (target - self.baseline)
        elif learner != "tree":
            raise ValueError("unrecognized learner")

    def _predict(self, z, mask):
        if not mask:
            return np.broadcast_to(self.baseline, (len(z), len(self.baseline)))
        cols = [j for i, g in enumerate(self.groups) if mask & (1 << i) for j in g]
        if self.learner == "ridge":
            weights = solve(
                self.gram[np.ix_(cols, cols)],
                self.cross[cols],
                assume_a="pos",
                check_finite=False,
            )
            # The same linear system as refitting ridge with an unpenalized intercept.
            return z[:, cols] @ weights + (self.baseline - self.center[cols] @ weights)
        x, y, _ = self.parts["fit"]
        tree = (
            DecisionTreeRegressor
            if self.task == "regression"
            else DecisionTreeClassifier
        )
        model = tree(max_depth=5, min_samples_leaf=10, random_state=731).fit(
            x[:, cols], y
        )
        if self.task == "regression":
            return model.predict(z[:, cols])[:, None]
        return model.predict_proba(z[:, cols])[:, -len(self.labels) :]

    def score(self, part, mask):
        if part not in ("discovery", "gate", "test") or not 0 <= mask < (
            1 << len(self.groups)
        ):
            raise ValueError("invalid scoring request")
        if (part, mask) in self.cache:
            return self.cache[part, mask]
        z, y, _ = self.parts[part]
        pred = self._predict(z, mask)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite predictions")
        if self.task == "regression":
            u = 1 - np.sum((y - pred[:, 0]) ** 2) / np.sum((y - y.mean()) ** 2)
        else:
            u = np.mean(
                [auc(y == c, p) for c, p in zip(self.labels, pred.T, strict=True)]
            )
        if not np.isfinite(u):
            raise ValueError("nonfinite utility")
        self.cache[part, mask] = float(u)
        return float(u)
