"""Independent direct ridge fits and literal subset scores for V14 diagnostics."""
import numpy as np
from scipy import sparse


def reference(X, y, task, trace):
    train, test, F = trace["rows"], trace["validation"], trace["context"]
    n = len(train)
    idx = np.r_[train, test]
    y = np.asarray(y)[idx]
    if task == "classification":
        labels, ids = np.unique(y, return_inverse=True)
        y = np.eye(len(labels))[ids]
    else:
        y = y.astype(float)[:, None]
        y /= np.max(np.abs(y[:n])) or 1.
    y = (y-y[0]) - (y[:n]-y[0]).mean(axis=0)
    def predict(ids):
        x = X[:, ids][idx]
        x = (x.toarray() if sparse.issparse(x) else x).astype(float)
        x -= x[0]
        x -= x[:n].mean(axis=0)
        sd = x[:n].std(axis=0)
        x = np.divide(x, sd, out=np.zeros_like(x), where=sd>0)
        gram = x[:n].T @ x[:n] + np.sqrt(n)*np.eye(x.shape[1])
        return x[n:] @ np.linalg.solve(gram, x[:n].T @ y[:n])

    base = predict(F)
    residual = y[n:]-base
    added = np.array([predict(np.r_[F, j])-base for j in trace["incoming"]])
    old = np.array([predict(np.r_[F, j])-base for j in trace["removed"]])
    q = len(added)
    rss = np.sum(residual**2)
    cost = np.maximum(0., rss-np.sum((residual-old)**2, axis=(1, 2)))
    cost += np.log1p(q)*rss/len(test)
    masks = ((np.arange(1 << q)[:, None] >> np.arange(q)) & 1).astype(float)
    scores = np.empty(len(masks))
    for i, mask in enumerate(masks):
        r = residual-added[mask.astype(bool)].sum(axis=0)
        scores[i] = rss - np.sum(r**2) - cost @ mask
    return scores


def subset_scores(matrix):
    masks = ((np.arange(1 << len(matrix))[:, None] >> np.arange(len(matrix))) & 1)
    return np.sum((masks @ np.triu(matrix)) * masks, axis=1)
