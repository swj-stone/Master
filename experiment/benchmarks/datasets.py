"""The original six panels and four additional offline sklearn benchmarks."""

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

from experiment.benchmarks import panels

EXTRA = dict(
    breast_cancer=datasets.load_breast_cancer,
    wine=datasets.load_wine,
    diabetes=datasets.load_diabetes,
    digits=datasets.load_digits,
)
DATASETS = panels.DATASETS + tuple(EXTRA)


def task_of(name):
    if name not in DATASETS:
        raise ValueError(name)
    if name in ("diabetes", "abalone"):
        return "regression"
    if name in ("isolet", "wine", "digits"):
        return "multiclass"
    return "binary"


def load_data(name):
    if name not in EXTRA:
        return panels.load_data(name)
    # Fit our own scaler. Use original units for Diabetes.
    b = EXTRA[name](**({"scaled": False} if name == "diabetes" else {}))
    X = pd.DataFrame(b.data, columns=list(map(str, b.feature_names)))
    y = np.asarray(b.target)
    folds = panels._folds(X, y, task_of(name) == "regression")
    if task_of(name) != "regression":
        for f in range(5):
            if len(np.unique(y[folds == f])) != len(np.unique(y)):
                raise ValueError("missing class")
    return X, y, folds


def prepare(name, X, y, folds, fold, cap):
    if name not in EXTRA:
        return panels.prepare(name, X, y, folds, fold, cap)
    if X.shape[1] > cap or fold not in range(5):
        raise ValueError("use full additional datasets with cap 100")
    # Each extra task has <=64 numeric columns, so no top-k screen is necessary.
    role = (folds - fold) % 5
    ix = {
        "fit": np.flatnonzero(role >= 3),
        "discovery": np.flatnonzero(role == 2),
        "gate": np.flatnonzero(role == 1),
        "test": np.flatnonzero(role == 0),
    }
    a = X.to_numpy(dtype=np.float64)
    keep = np.ptp(a[ix["fit"]], axis=0) > 0
    a = a[:, keep]
    scaler = StandardScaler().fit(a[ix["fit"]])
    parts = {
        k: (scaler.transform(a[indices]), y[indices], indices)
        for k, indices in ix.items()
    }
    return parts, [[i] for i in range(a.shape[1])], list(X.columns[keep])
