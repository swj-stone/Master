"""Regression tests for fit-only screening and grouped feature semantics."""

import numpy as np
import pytest
from sklearn.feature_selection import f_classif, f_regression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rankers import _order, rankings


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_rankings_are_fit_only_reproducible_group_permutations(task):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(450, 5))
    signal = x[:, 3] + 0.05 * rng.normal(size=len(x))
    if task == "binary":
        y = np.where(signal >= 0, 5, -3)
    elif task == "multiclass":
        y = np.digitize(signal, [-0.45, 0.45]) + 2
    else:
        y = signal
    x = StandardScaler().fit_transform(x)
    groups = [[j] for j in range(x.shape[1])]
    saved_x, saved_y = x.copy(), y.copy()
    ranking = rankings(x, y, groups, task, 731)
    assert ranking == rankings(x, y, groups, task, 731)
    assert set(ranking) == {"f_score", "mi", "ridge_coef", "extra_trees"}
    for order in ranking.values():
        assert sorted(order) == list(range(len(groups)))
        assert order[0] == 3
    np.testing.assert_array_equal(x, saved_x)
    np.testing.assert_array_equal(y, saved_y)
    f = f_regression if task == "regression" else f_classif
    assert ranking["f_score"] == np.argsort(-f(x, y)[0]).tolist()
    if task == "regression":
        target = y[:, None]
    elif task == "binary":
        target = (y == 5).astype(float)[:, None]
    else:
        target = np.eye(3)[y - 2]
    coefs = np.atleast_2d(Ridge(alpha=1).fit(x, target).coef_)
    assert ranking["ridge_coef"] == np.argsort(-np.linalg.norm(coefs, axis=0)).tolist()


def test_one_hot_group_is_one_factor():
    rng = np.random.default_rng(4)
    levels = np.tile([0, 1, 2], 180)
    x = np.column_stack(
        [rng.normal(size=len(levels)), np.eye(3)[levels], rng.normal(size=len(levels))]
    )
    x = StandardScaler().fit_transform(x)
    # The response is non-monotone in the integer level code.
    y = (levels == 1) + rng.normal(scale=0.05, size=len(levels))
    ranking = rankings(x, y, [[0], [1, 2, 3], [4]], "regression", 731)
    for order in ranking.values():
        assert order[0] == 1 and sorted(order) == [0, 1, 2]


def test_ties_use_input_order_and_bad_groups_are_rejected():
    assert _order([5, 8, 8, 2, 5]) == [1, 2, 0, 4, 3]
    x = np.ones((12, 3))
    with pytest.raises(ValueError, match="partition"):
        rankings(x, np.arange(12), [[0], [0, 2]], "regression", 731)
