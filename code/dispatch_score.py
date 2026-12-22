"""Fixed-cut and size-matched control cohorts, with bounded row utilities."""

from hashlib import sha256

import numpy as np


SEED = 819227
MASKS = 256


def memberships(name, fold, role, ids, z, median):
    """Compute lower-cohort masks from covariates and original IDs alone."""
    ids, z = np.asarray(ids), np.asarray(z)
    if role not in ("validation", "test") or fold not in range(5):
        raise ValueError("invalid role or rotation")
    if ids.ndim != 1 or ids.shape != z.shape or np.unique(ids).size != len(ids):
        raise ValueError("need distinct original IDs aligned with the projections")
    if not np.isfinite(median) or not np.isfinite(z).all():
        raise ValueError("nonfinite projection or cut")
    pc = z <= median
    count = int(pc.sum())
    if count in (0, len(pc)):
        raise ValueError(
            f"empty PC cohort for {name} fold {fold} {role}: "
            f"lower={count}, upper={len(pc) - count}, fit median={median}"
        )
    seed = [SEED, *name.encode("utf-8"), int(fold), int(role == "test")]
    order = np.random.default_rng(seed).permutation(np.argsort(ids))
    random = np.zeros(len(ids), dtype=bool)
    random[order[:count]] = True
    return {"pc": pc, "random": random}, seed


def simplex(a):
    """Euclidean projection of each matrix row onto the probability simplex."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("invalid simplex input")
    # Translation leaves the projection unchanged. Coordinates below the
    # maximum by more than one cannot receive positive mass.
    centered = np.maximum(a - a.max(axis=1, keepdims=True), -1.0)
    ordered = np.sort(centered, axis=1)[:, ::-1]
    offsets = (ordered.cumsum(axis=1) - 1.0) / np.arange(1, a.shape[1] + 1)
    theta = offsets.max(axis=1, keepdims=True)
    return np.maximum(centered - theta, 0.0)


def _describe(ix, y, ids, z, classes):
    n = len(ix)
    counts = {str(c): int(np.count_nonzero(y[ix] == c)) for c in classes}
    return dict(
        n=n, weight_per_row=1.0 / n, ess=n,
        projection_mean=float(z[ix].mean()),
        class_counts=counts,
        class_frequencies={k: v / n for k, v in counts.items()},
        id_sha256=sha256(np.sort(ids[ix]).astype("<i8").tobytes()).hexdigest(),
    )


def score(name, fold, role, task, yfit, y, ids, z, median, predict):
    """Score one phase only. The caller unlocks test evaluation after selection.

    Each mask is requested exactly once. A row's loss is computed once and
    averaged in both regimes. Empty classes contribute zero rows, as usual
    for empirical means. No class-wise division is needed.
    """
    ids, z = np.asarray(ids), np.asarray(z, dtype=float)
    splits, seed = memberships(name, fold, role, ids, z, median)
    yfit, y = np.asarray(yfit), np.asarray(y)
    if (y.shape != ids.shape or yfit.ndim != 1 or not yfit.size
            or not np.isfinite(y).all() or not np.isfinite(yfit).all()):
        raise ValueError("invalid targets")
    variance = None
    if task == "regression":
        classes = np.array([])
        width = 1
        variance = float(np.var(yfit, dtype=float, ddof=0))
        if not 0 < variance < np.inf:
            raise ValueError("need positive finite population variance on training rows")
    elif task in ("binary", "multiclass"):
        classes = np.unique(yfit)
        if not np.isin(y, classes).all() or len(classes) < 2:
            raise ValueError("target inconsistent with training labels")
        if task == "binary" and len(classes) != 2:
            raise ValueError("binary task needs two training labels")
        target = np.searchsorted(classes, y)
        width = 1 if task == "binary" else len(classes)
    else:
        raise ValueError("unknown task")
    metadata = dict(
        dataset=name, fold=int(fold), role=role, task=task, fit_median=float(median),
        random_seed=seed, fit_variance=variance, classes=classes.tolist(),
        rows=len(y), masks=MASKS, row_scores=len(y)*MASKS,
        cohort_means=4*MASKS,
    )
    indices, tables = {}, {}
    for regime, first in splits.items():
        indices[regime] = dict(first=np.flatnonzero(first), second=np.flatnonzero(~first))
        metadata[regime] = {
            side: _describe(ix, y, ids, z, classes) for side, ix in indices[regime].items()
        }
        tables[regime] = dict(first=[], second=[])
    for mask in range(MASKS):
        pred = np.asarray(predict(mask), dtype=float)
        if pred.shape != (len(y), width) or not np.isfinite(pred).all():
            raise ValueError(f"invalid predictions for mask {mask}")
        if task == "regression":
            loss = np.minimum((y - pred[:, 0])**2 / variance, 1.0)
        elif task == "binary":
            loss = (target - np.clip(pred[:, 0], 0.0, 1.0))**2
        else:
            residual = simplex(pred)
            residual[np.arange(len(y)), target] -= 1.0
            loss = 0.5 * np.einsum("ij,ij->i", residual, residual)
        utility = np.clip(1.0 - loss, 0.0, 1.0)
        for regime, cohorts in indices.items():
            for side, ix in cohorts.items():
                tables[regime][side].append(float(utility[ix].mean()))
    return tables, metadata
