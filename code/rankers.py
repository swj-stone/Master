"""Fit-only ranking baselines for the panels defined in panels.py.

The single multi-column group in these benchmarks is a one-hot factor.
Filter scores treat the factor as one discrete variable. Embedded methods
fit all expanded columns and combine their importances by original group.
"""

from time import perf_counter_ns

import numpy as np
from scipy.stats import f_oneway
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import (
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Ridge


def _order(scores):
    """Descending scores, breaking ties by the feature's original position."""
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("undefined ranking score")
    return np.argsort(-scores, kind="stable").tolist()


def rankings(x, y, groups, task, seed, *, raw=None, timing=None):
    """Rank all groups from strongest to weakest using only standardized fit rows.

    F uses univariate regression or classification scores. For a one-hot
    regression factor it uses a single ANOVA of the target across levels.
    MI uses three neighbors for continuous variables, with binary predictors
    and one-hot factors flagged as discrete. Ridge uses the group coefficient
    Frobenius norm. ExtraTrees uses total impurity importance per group.
    Optional raw and timing dictionaries receive per-group scores and elapsed
    milliseconds per scoring stage. Factor encoding is computed once before
    those stages. Their times exclude final sorting and score export.
    """
    if task not in {"binary", "multiclass", "regression"}:
        raise ValueError("unsupported task")
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError("expected a feature matrix and aligned response vector")
    columns = [j for group in groups for j in group]
    if not groups or not all(groups) or sorted(columns) != list(range(x.shape[1])):
        raise ValueError("groups must partition all feature columns")

    regression = task == "regression"
    factors = {}
    for i, cols in enumerate(groups):
        if len(cols) > 1:
            # Reconstruct categorical levels without relying on the dummy scale.
            _, index = np.unique(x[:, cols], axis=0, return_inverse=True)
            factors[i] = index.ravel()
    if timing is not None:
        start = perf_counter_ns()
    test = f_regression if regression else f_classif
    column_f = test(x, y)[0]
    f_scores = [column_f[cols].max() for cols in groups]
    if regression:
        for i, factor in factors.items():
            f_scores[i] = f_oneway(
                *(y[factor == c] for c in np.unique(factor))
            ).statistic

    if timing is not None:
        timing["f_score_ms"] = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
    variables = np.column_stack(
        [factors[i] if i in factors else x[:, cols[0]] for i, cols in enumerate(groups)]
    )
    discrete = np.all(
        (variables == variables.min(axis=0)) | (variables == variables.max(axis=0)),
        axis=0,
    )
    for i in factors:
        discrete[i] = True
    # Binary predictors are standardized, so their two levels may be nonintegers.
    # Use categorical codes for MI without changing the underlying partition.
    for i in np.flatnonzero(discrete):
        variables[:, i] = np.unique(variables[:, i], return_inverse=True)[1]
    mi_test = mutual_info_regression if regression else mutual_info_classif
    mi = mi_test(
        variables,
        y,
        discrete_features=discrete,
        n_neighbors=3,
        random_state=seed,
        n_jobs=1,
    )

    if timing is not None:
        timing["mi_ms"] = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
    if regression:
        target = y[:, None]
    else:
        classes = np.unique(y)
        labels = classes[1:] if task == "binary" else classes
        target = (y[:, None] == labels).astype(float)
    # Match the downstream ridge oracle, including its unpenalized intercept.
    model = Ridge(alpha=1.0, solver="cholesky").fit(x, target)
    coefficients = np.atleast_2d(model.coef_)
    norms = [np.linalg.norm(coefficients[:, cols]) for cols in groups]

    if timing is not None:
        timing["ridge_coef_ms"] = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
    forest = ExtraTreesRegressor if regression else ExtraTreesClassifier
    trees = forest(n_estimators=100, min_samples_leaf=5, random_state=seed, n_jobs=1)
    importances = trees.fit(x, y).feature_importances_
    impurity = [importances[cols].sum() for cols in groups]
    if timing is not None:
        timing["extra_trees_ms"] = (perf_counter_ns() - start) / 1e6
    scores = dict(f_score=f_scores, mi=mi, ridge_coef=norms, extra_trees=impurity)
    if raw is not None:
        raw.update({name: list(map(float, values)) for name, values in scores.items()})
    return {name: _order(values) for name, values in scores.items()}
