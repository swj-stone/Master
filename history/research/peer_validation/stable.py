"""Single-peer scores on distinct nonconstant predictors, with an unadjusted width."""
import numpy as np
from scipy import sparse

from research.fast_single.selector import (
    MAX_FEATURES, PEERS, ROWS, _native_csr, _panel_scores, _response, prepare_sampler,
    select_fast,
)


def _tied_groups(keys, columns):
    """Yield only groups whose inexpensive signatures coincide (in input order)."""
    if len(columns) < 2:
        return
    order = np.lexsort(keys)
    tied = np.ones(len(order) - 1, dtype=bool)
    for key in keys:
        ordered = key[order]
        tied &= ordered[1:] == ordered[:-1]
    starts = np.flatnonzero(tied & ~np.r_[False, tied[:-1]])
    stops = np.flatnonzero(tied & ~np.r_[tied[1:], False]) + 2
    for start, stop in zip(starts, stops):
        yield columns[order[start:stop]]


def _dense_representatives(X):
    n, p = X.shape
    columns = np.arange(p)
    owner = columns.copy()
    rows = np.linspace(0, n - 1, min(n, 8), dtype=np.intp)
    probe = X[rows]
    maybe_constant = np.flatnonzero(np.all(probe == probe[0], axis=0))
    for j in maybe_constant:
        if np.all(X[:, j] == probe[0, j]):
            owner[j] = -1
    active = columns[owner >= 0]
    for group in _tied_groups(probe[:, active], active):
        seen = {}
        for j in group:
            values = np.array(X[:, j], copy=True)
            if np.issubdtype(values.dtype, np.floating):
                values[values == 0] = 0  # normalize negative zero for exact keys
            owner[j] = seen.setdefault(values.tobytes(), j)
    return owner


def _sparse_representatives(X):
    n, p = X.shape
    csc = X.tocsc(copy=False)
    if not csc.has_canonical_format or np.any(csc.data == 0):
        csc = csc.copy()
        csc.sum_duplicates()
        csc.eliminate_zeros()
        csc.sort_indices()
    columns = np.arange(p)
    owner = columns.copy()
    sizes = np.diff(csc.indptr)
    owner[sizes == 0] = -1
    for j in np.flatnonzero(sizes == n):
        begin, end = csc.indptr[j:j + 2]
        if np.all(csc.data[begin:end] == csc.data[begin]):
            owner[j] = -1
    active = columns[owner >= 0]
    if len(active) < 2:
        return owner
    starts, ends = csc.indptr[active], csc.indptr[active + 1] - 1
    keys = (sizes[active], csc.indices[starts], csc.indices[ends],
            csc.data[starts], csc.data[ends])
    for group in _tied_groups(keys, active):
        if sizes[group[0]] <= 2:
            # The cheap key already describes every stored row and value.
            owner[group] = group[0]
            continue
        seen = {}
        for j in group:
            begin, end = csc.indptr[j:j + 2]
            key = (csc.indices[begin:end].tobytes(), csc.data[begin:end].tobytes())
            owner[j] = seen.setdefault(key, j)
    return owner


def select_stable(X, y, *, task, seed=1129):
    """Use one representative per exact training-column class; keep all on zero signal.

    Constant columns are excluded from the peer universe. All returned columns,
    ranks and peer indices use original column coordinates. Tied representatives
    are ordered by their first occurrence. No near-duplicate tolerance is used.
    """
    y = np.asarray(y)
    is_sparse = sparse.issparse(X)
    X = _native_csr(X) if is_sparse else np.asarray(X)
    if X.ndim != 2 or min(X.shape) < 1 or y.shape != (X.shape[0],):
        raise ValueError("Expected a nonempty matrix and aligned response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = X.shape
    columns = np.arange(p)
    owner = _sparse_representatives(X) if is_sparse else _dense_representatives(X)
    reps = np.flatnonzero(owner == columns)
    q = len(reps)
    if q <= MAX_FEATURES:
        if q == p:
            working = X
        elif q:
            working = X[:, reps]
        else:
            working = X[:, :1]  # preserve the original label and input checks
        _, local = select_fast(working, y, task=task, seed=seed)
        layers = local["tier_scores"][:, :q]
        m = local["sketch_size"]
        peers = reps
    else:
        m = min(n, ROWS)
        rows = np.arange(m, dtype=np.int64)
        if n > m:
            prepare_sampler().sample_rows(n, m, seed, rows.ctypes.data)
        chosen = np.random.default_rng([int(seed), 963221]).choice(q, size=PEERS, replace=False)
        peers = reps[chosen]
        target, sums, nclass, _ = _response(y, rows, task)
        if q == p:
            working, local_rows = X, rows
        else:
            working = X[rows][:, reps] if is_sparse else X[np.ix_(rows, reps)]
            local_rows = np.arange(m, dtype=np.int64)
        layers = _panel_scores(working, local_rows, chosen, target, sums, nclass)
    scores = np.minimum(layers[0], layers[1])
    if q and np.max(scores) > 0.:
        scaled = scores / np.max(scores)
        width = min(np.count_nonzero(scores > 0), int(np.ceil(scaled.sum()**2 / (scaled @ scaled))))
        cutoff = np.partition(scores, q - width)[q - width]
        keep = scores > cutoff
        tied = np.flatnonzero(scores == cutoff)
        keep[tied[:width - np.count_nonzero(keep)]] = True
        selected = reps[keep]
    else:
        selected = columns
    if q < p:
        expanded = np.zeros((2, p), dtype=layers.dtype)
        active = owner >= 0
        expanded[:, active] = layers[:, np.searchsorted(reps, owner[active])]
        layers = expanded
        scores = np.minimum(layers[0], layers[1])
    return selected, dict(width=len(selected), selected_width=len(selected), rank=scores,
                          tier_scores=layers, tiers=(0, 1) if q > 1 else (0,),
                          sketch_size=m, peers=peers, distinct_nonconstant=q)
