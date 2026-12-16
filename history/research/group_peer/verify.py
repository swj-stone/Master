"""Direct least squares check for the three nested group scores."""
import numpy as np
from scipy import sparse


def direct(X, y, task, rows, check, ids, r, w):
    # Use dense columns only within this reference. No native moment helpers.
    ix = np.r_[rows, check]
    x = X[ix][:, ids]
    x = (x.toarray() if sparse.issparse(x) else x).astype(float)
    m = len(rows)
    x -= x[0].copy()
    x -= x[:m].mean(axis=0)
    norm = np.linalg.norm(x[:m], axis=0)
    x = np.divide(x, norm, out=np.zeros_like(x), where=norm>0.)
    y = np.asarray(y)[ix]
    if task == "classification":
        values, index = np.unique(y, return_inverse=True)
        y = np.eye(len(values))[index]
    else:
        y = y.astype(float)[:, None]
        y -= y[0].copy()
    fit = y[:m]-y[:m].mean(axis=0)
    target = (y[m:]-y[m:].mean(axis=0)).ravel()
    total = target @ target
    if total == 0.:
        return None
    residual = total
    gains, design = [], []
    for z in np.split(x, [r, len(ids)-w], axis=1):
        score = z[m:] @ (z[:m].T @ fit)
        design.append((score-score.mean(axis=0)).ravel())
        mat = np.column_stack(design)
        pred = mat @ np.linalg.lstsq(mat, target, rcond=1.e-10)[0]
        sse = np.sum((target-pred)**2)
        gains.append((residual-sse)/total)
        residual = sse
    return np.asarray(gains)
