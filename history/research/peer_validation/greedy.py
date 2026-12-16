"""Greedy RLS (Pahikkala et al., ICMLA 2010), minimizing exact squared LOO residuals.

Independent implementation of the feature-addition inverse update. The fixed design
is train-standardized, with ridge penalty 1 and a penalized constant feature of 1.
"""
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import sparse
from sklearn.preprocessing import StandardScaler


def eligible(X, y, task):
    """Predeclared work budget, based only on input shape and training labels."""
    n, p = X.shape
    if n * p * p > 8_000_000:
        return False
    classes = len(np.unique(y)) if task == "classification" else 1
    outputs = 1 if classes <= 2 else classes
    return n * p * p * outputs <= 8_000_000


@njit(cache=True)
def _select(columns, y, width):
    p, n = columns.shape
    outputs = y.shape[1]
    # G=(I+11'+X_S X_S')^-1. Start with just the constant feature.
    bias_factor = 1.0 / (n + 1.0)
    diagonal = np.full(n, 1.0 - bias_factor)
    alpha = y.copy()
    for t in range(outputs):
        alpha[:, t] -= bias_factor * np.sum(y[:, t])
    projected = columns.copy()
    for j in range(p):
        projected[j] -= bias_factor * np.sum(columns[j])
    used = np.zeros(p, dtype=np.bool_)
    order = np.empty(width, dtype=np.int64)
    errors = np.empty(width)
    outcome_projection = np.empty(outputs)
    for step in range(width):
        best, best_loss = -1, np.inf
        for j in range(p):
            if used[j]:
                continue
            v = projected[j]
            factor = 1.0 / (1.0 + np.dot(columns[j], v))
            for t in range(outputs):
                outcome_projection[t] = factor * np.sum(columns[j] * alpha[:, t])
            loss = 0.0
            for i in range(n):
                inverse_diagonal = 1.0 / (diagonal[i] - factor * v[i] * v[i])
                for t in range(outputs):
                    loo_residual = (alpha[i, t] - v[i] * outcome_projection[t]) * inverse_diagonal
                    loss += loo_residual * loo_residual
            if loss < best_loss:
                best, best_loss = j, loss
        if best < 0:
            raise ValueError("No finite Greedy RLS candidate")
        order[step], errors[step], used[best] = best, best_loss / (n * outputs), True
        if step + 1 == width:
            break
        v = projected[best]
        factor = 1.0 / (1.0 + np.dot(columns[best], v))
        diagonal -= factor * v * v
        for t in range(outputs):
            alpha[:, t] -= v * (factor * np.sum(columns[best] * alpha[:, t]))
        for j in range(p):
            if not used[j]:
                projected[j] -= v * (factor * np.dot(columns[j], v))
    return order, errors


@lru_cache(maxsize=1)
def prepare():
    _select(np.array([[0., 1.], [1., 0.]]), np.array([[0.], [1.]]), 1)


def select_greedy(X, y, *, task, seed=1129, width):
    if not 1 <= width <= X.shape[1] or X.shape[0] < 2:
        raise ValueError("Invalid Greedy RLS dimensions")
    x = X.toarray() if sparse.issparse(X) else X
    columns = np.ascontiguousarray(StandardScaler().fit_transform(np.asarray(x, dtype=np.float64)).T)
    if task == "regression":
        targets = np.asarray(y, dtype=np.float64)[:, None]
    elif task == "classification":
        labels, ids = np.unique(y, return_inverse=True)
        targets = ((2.0 * ids - 1.0)[:, None] if len(labels) == 2 else
                   2.0 * np.eye(len(labels))[ids] - 1.0)
    else:
        raise ValueError("Unknown task")
    order, errors = _select(columns, np.ascontiguousarray(targets), width)
    return np.sort(order), dict(order=order, loo_mse=errors)
