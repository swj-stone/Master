"""Local benchmarks and independent roles for the MinPI experiments.

Groups for splitting are exact matches on all numeric input columns, before
screening. They identify duplicate vectors, not people, speakers or accounts.
"""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_selection import f_classif, f_regression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("spambase", "madelon", "isolet", "gisette", "credit_card_fraud", "abalone")
SEED = 731
N_FOLDS = 5


def _row_groups(X):
    # Bytewise equality is exact here. Normalize signed zeros before comparison.
    a = np.array(X, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(a).all():
        raise ValueError("non-finite predictor")
    a[a == 0] = 0.0
    rows = a.view(np.dtype((np.void, a.strides[0]))).ravel()
    return np.unique(rows, return_inverse=True)[1].ravel()


def _pure_class_folds(labels, counts):
    """Balance rows by class without running a group search for every transaction."""
    rng = np.random.default_rng(SEED)
    assigned = np.empty(len(labels), dtype=int)
    for label in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == label))
        ids = ids[np.argsort(-counts[ids], kind="stable")]
        order = rng.permutation(N_FOLDS)
        load = np.zeros(N_FOLDS, dtype=int)
        for i in ids:
            j = load.argmin()
            assigned[i] = order[j]
            load[j] += counts[i]
    return assigned


def _folds(X, y, regression):
    groups = _row_groups(X)
    counts = np.bincount(groups)
    kwargs = dict(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = np.empty(len(y), dtype=int)
    if regression:
        splits = GroupKFold(**kwargs).split(X, y, groups)
    elif len(counts) == len(y):
        splits = StratifiedKFold(**kwargs).split(X, y)
    else:
        labels = np.empty(len(counts), dtype=y.dtype)
        labels[groups] = y
        if np.array_equal(labels[groups], y):
            return _pure_class_folds(labels, counts)[groups]
        # Conflicting labels still belong to the same predictor group.
        splits = StratifiedGroupKFold(**kwargs).split(X, y, groups)
    for fold, (_, held_out) in enumerate(splits):
        folds[held_out] = fold
    return folds


def load_data(name):
    """Return X, numeric y and one fixed assignment of raw rows to five folds."""
    if name not in DATASETS:
        raise ValueError(f"unsupported dataset: {name}")
    config = ROOT / "configs" / f"{name}.yaml"
    spec = yaml.safe_load(config.read_text(encoding="utf-8"))["dataset"]
    path = ROOT / "data" / "raw" / f"{name}.csv"
    if spec["id"] != name or ROOT / spec["raw_path"] != path:
        raise ValueError(f"unexpected dataset configuration for {name}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != spec["raw_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        stream.seek(0)
        X = pd.read_csv(stream)
    y = pd.to_numeric(X.pop(spec["target"])).to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("non-finite target")
    regression = spec["task"] == "regression"
    folds = _folds(X, y, regression)
    for f in range(N_FOLDS):
        labels = y[folds == f]
        if not len(labels) or (not regression and len(np.unique(labels)) != len(np.unique(y))):
            raise ValueError(f"empty fold or missing class in {name} fold {f}")
    return X, y, folds


def prepare(name, X, y, folds, fold, cap):
    """Screen on fit only. Each mask bit indexes one original feature group.

    Return parts[role] = (standardized X, y, positional row IDs), groups and
    corresponding labels. Rows within each role retain their original order.
    """
    if name not in DATASETS or fold not in range(N_FOLDS) or cap < 1:
        raise ValueError("invalid dataset, fold or cap")
    if len(X) != len(y) or len(X) != len(folds) or not np.array_equal(
        np.unique(folds), np.arange(N_FOLDS)
    ):
        raise ValueError("expected aligned rows and five nonempty folds")
    role = (folds - fold) % N_FOLDS
    indices = {
        "fit": np.flatnonzero(role >= 3),
        "discovery": np.flatnonzero(role == 2),
        "gate": np.flatnonzero(role == 1),
        "test": np.flatnonzero(role == 0),
    }
    fit = indices["fit"]
    train = X.iloc[fit].to_numpy(dtype=np.float64)
    keep = np.flatnonzero(np.ptp(train, axis=0) > 0)
    if not len(keep):
        raise ValueError("all predictors constant on fit rows")
    if len(keep) > cap:
        score = f_regression if name == "abalone" else f_classif
        values = score(train[:, keep], y[fit])[0]
        # Stable ties favor earlier raw columns. Restore raw order for masks.
        keep = np.sort(keep[np.argsort(-values, kind="stable")[:cap]])
    labels = list(X.columns[keep])
    expanded, groups = [], []
    cursor = 0
    for col in keep:
        arr = X.iloc[:, [col]].to_numpy(dtype=np.float64)
        if name == "abalone" and X.columns[col] == "Sex":
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            arr = encoder.fit(arr[fit]).transform(arr)
        expanded.append(arr)
        groups.append(list(range(cursor, cursor + arr.shape[1])))
        cursor += arr.shape[1]
    design = np.hstack(expanded)
    scaler = StandardScaler().fit(design[fit])
    parts = {
        key: (scaler.transform(design[ix]), y[ix], ix)
        for key, ix in indices.items()
    }
    return parts, groups, labels
