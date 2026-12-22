"""Score the same 256 fitted models on hard, soft and homogeneous cohorts."""

import numpy as np


REGIMES = ("hard", "soft", "iid")


def _hard(y, z, ids, labels):
    """Lower rank half within each class (globally for regression)."""
    lower = np.zeros(len(z), dtype=bool)
    strata = [np.arange(len(z))] if labels is None else [
        np.flatnonzero(y == c) for c in labels
    ]
    for ix in strata:
        if len(ix) < 2:
            raise ValueError("two observations required per hard stratum")
        order = np.lexsort((ids[ix], z[ix]))
        lower[ix[order[:len(ix) // 2]]] = True
    return lower


def _ess(w):
    return float(w.sum() ** 2 / np.sum(w * w))


def _describe(w, y, z, labels):
    active = w > 0
    counts, ess = {}, {}
    if labels is not None:
        for c in labels:
            ix = active & (y == c)
            if not ix.any():
                raise ValueError("missing cohort class")
            counts[str(c)] = int(ix.sum())
            ess[str(c)] = _ess(w[ix])
    return dict(
        n=int(active.sum()), weight_sum=float(w.sum()), ess=_ess(w),
        projection_mean=float(np.average(z, weights=w)),
        class_counts=counts, class_ess=ess,
    )


def _weighted_auc(pos, pred, weights):
    """Weighted positive-negative concordance for multiple weight vectors.

    Sort only the smaller class. Search its cumulative mass at both ends
    of each tie block, so tied pairs contribute half their weight product.
    """
    small, large = np.flatnonzero(pos), np.flatnonzero(~pos)
    if len(small) > len(large):
        small, large = large, small
        pred = -pred
    order = small[np.argsort(pred[small])]
    a, b = pred[order], pred[large]
    prefix = np.zeros((len(weights), len(order) + 1))
    np.cumsum(weights[:, order], axis=1, out=prefix[:, 1:])
    larger_weights = weights[:, large]
    denom = prefix[:, -1] * larger_weights.sum(axis=1)
    if np.any(denom <= 0):
        raise ValueError("both classes required in every cohort")
    # Here the sorted small class plays the positive role.
    lo = a.searchsorted(b, "left")
    hi = a.searchsorted(b, "right")
    losses = np.einsum("ij,ij->i", larger_weights, prefix[:, lo] + prefix[:, hi])
    return 1.0 - losses / (2 * denom)


class _Cohorts:
    def __init__(self, parts, projections, names, median, labels):
        self.names = names
        y = np.concatenate([parts[k][1] for k in names])
        ids = np.concatenate([parts[k][2] for k in names])
        z = np.concatenate([projections[k] for k in names])
        if z.shape != y.shape or not np.isfinite(z).all():
            raise ValueError("invalid projection")
        lower = _hard(y, z, ids, labels)
        soft = np.where(z <= median, 9.0, 1.0)
        iid = np.arange(len(y)) < len(parts[names[0]][1])
        # The intact test table serves as both homogeneous endpoints.
        self.weights = np.stack([lower, ~lower, soft, 10 - soft, iid,
                                 ~iid if len(names) == 2 else iid])
        self.meta = {}
        self.tables = {}
        for i, regime in enumerate(REGIMES):
            self.meta[regime] = {
                side: _describe(self.weights[2*i+j], y, z, labels)
                for j, side in enumerate(("first", "second"))
            }
            self.tables[regime] = dict(first=[], second=[])
        if labels is None:
            self.y = y.astype(float)
            means = np.average(self.y[None, :] + np.zeros_like(self.weights),
                               axis=1, weights=self.weights)
            self.sst = (self.weights * (self.y - means[:, None]) ** 2).sum(axis=1)
            if np.any(self.sst <= 0):
                raise ValueError("constant regression target in a cohort")
            self.targets = None
        else:
            classes = labels[1:] if len(labels) == 2 else labels
            self.targets = [y == c for c in classes]

    def add(self, predictions):
        pred = np.concatenate([predictions[k] for k in self.names])
        columns = 1 if self.targets is None else len(self.targets)
        if pred.shape != (self.weights.shape[1], columns) or not np.isfinite(pred).all():
            raise ValueError("invalid model predictions")
        if self.targets is None:
            mse = np.einsum("ij,j->i", self.weights, (self.y - pred[:, 0]) ** 2)
            scores = 1.0 - mse / self.sst
        else:
            scores = np.mean([
                _weighted_auc(pos, p, self.weights)
                for pos, p in zip(self.targets, pred.T, strict=True)
            ], axis=0)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite cohort utility")
        for i, regime in enumerate(REGIMES):
            self.tables[regime]["first"].append(float(scores[2*i]))
            self.tables[regime]["second"].append(float(scores[2*i+1]))


def score(parts, projections, task, predict):
    """Return separate raw validation and external tables, plus cohort summaries.

    Fit alone provides the projection median and class order. The lower
    cohort uses floor(n/2) rows per stratum. Soft weights favor z <= median
    in the first environment, and z > median in the second. No decisions
    are made here. A caller must lock validation choices before joining test.
    """
    if task not in ("binary", "multiclass", "regression"):
        raise ValueError("unknown task")
    labels = None if task == "regression" else np.unique(parts["fit"][1])
    median = float(np.median(projections["fit"]))
    if not np.isfinite(median):
        raise ValueError("invalid fit projection median")
    val = _Cohorts(parts, projections, ("discovery", "gate"), median, labels)
    test = _Cohorts(parts, projections, ("test",), median, labels)
    for mask in range(256):
        predictions = predict(mask)
        val.add(predictions)
        test.add(predictions)
    meta = dict(fit_median=median, validation=val.meta, external=test.meta)
    return val.tables, test.tables, meta
