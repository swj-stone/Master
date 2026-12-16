"""Check the fast LOO update against explicit left-out ridge fits at every step."""
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from research.peer_validation.greedy import select_greedy


@pytest.mark.parametrize("task,classes", [("regression", 0), ("classification", 2), ("classification", 3)])
def test_greedy_path_against_explicit_loo(task, classes):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(14, 6))
    y = rng.normal(size=14) if classes == 0 else np.arange(14) % classes
    if classes == 0:
        Y = y[:, None]
    elif classes == 2:
        Y = (2.0 * y - 1.0)[:, None]
    else:
        Y = 2.0 * np.eye(classes)[y] - 1.0
    design = StandardScaler().fit_transform(X)
    selected = []
    observed = []
    for _ in range(4):
        losses = {}
        for j in range(X.shape[1]):
            if j in selected:
                continue
            Z = np.column_stack([np.ones(X.shape[0]), design[:, selected + [j]]])
            errors = []
            for i in range(len(y)):
                keep = np.arange(len(y)) != i
                train = Z[keep]
                beta = np.linalg.solve(train.T @ train + np.eye(Z.shape[1]), train.T @ Y[keep])
                errors.extend((Y[i] - Z[i] @ beta)**2)
            losses[j] = np.mean(errors)
        selected.append(min(losses, key=losses.get))
        observed.append(losses[selected[-1]])
    _, result = select_greedy(X, y, task=task, width=4)
    np.testing.assert_array_equal(result["order"], selected)
    np.testing.assert_allclose(result["loo_mse"], observed, rtol=1e-11)
