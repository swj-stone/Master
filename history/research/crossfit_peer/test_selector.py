"""Check the V8 filter against explicit held-out residual predictions in NumPy."""
import numpy as np
import pytest
from scipy import sparse

from research.crossfit_peer import selector
from research.fused_peer.selector import prepare, select_v4
from research.residual_peer.selector import select_unadjusted
from research.residual_peer.test_selector import redundant


COUNTS = ("proposed", "checked", "accepted", "rejected", "n_validation")
INACTIVE = (0,) * len(COUNTS)


def test_fallback_check_ignores_prediction_metadata():
    from research.crossfit_peer.benchmark import check_swaps

    refs = {name: (np.array([1, 3]),) for name in ("v4", "unadjusted", "v8")}
    record = dict(zip(COUNTS, INACTIVE), k=2, score=.65, cols_sha="support")
    check_swaps(78, refs, record, 294)
    with pytest.raises(ValueError):
        check_swaps(78, refs, {**record, "checked": 1}, 294)


def split(n, seed):
    """Draw ordered ranks with V4's sampler, expanding the complement explicitly."""
    first = np.empty(384, dtype=np.int64)
    prepare().sample_rows(n, len(first), seed, first.ctypes.data)
    rest = np.setdiff1d(np.arange(n, dtype=np.int64), first, assume_unique=True)
    offsets = np.empty(min(len(rest), 384), dtype=np.int64)
    prepare().sample_rows(len(rest), len(offsets), seed ^ 0x71de2c7405ab3f91, offsets.ctypes.data)
    return first, rest[offsets]


def gains(x, y, fit, test, anchors):
    """Refit the anchor model and each one-column correction using augmented least squares."""
    rows = np.r_[fit, test]
    m = len(fit)
    z = x[rows].astype(float)
    z -= z[0].copy()
    z -= z[:m].mean(axis=0)
    norms = np.linalg.norm(z[:m], axis=0)
    z[:, norms == 0.] = 0.
    z *= np.sqrt(m) / np.where(norms > 0., norms, 1.)
    target = y[rows].astype(float)
    target -= target[0].copy()
    target -= target[:m].mean(axis=0)

    def ridge(block, response):
        p = block.shape[1]
        design = np.vstack((block[:m], m**.25 * np.eye(p)))
        rhs = np.pad(response[:m], ((0, p), (0, 0)))
        return np.linalg.lstsq(design, rhs, rcond=None)[0]

    basis = z[:, :anchors]
    residual = target - basis @ ridge(basis, target)
    before = np.sum(residual[m:]**2)
    votes, scores = [], []
    for j in range(anchors, z.shape[1]):
        col = z[:, j:j+1]
        votes.append(np.sum((col[:m].T @ residual[:m])**2) / (m + np.sqrt(m)))
        error = residual[m:] - col[m:] @ ridge(col, residual)
        scores.append(before - np.sum(error**2))
    return np.array(votes), np.array(scores)


def reference(x, y, task, seed, trace=None):
    """Use the frozen V4 and unadjusted V6 proposals only. Recompute pairing and both votes."""
    n, p = x.shape
    base = select_v4(x, y, task=task, seed=seed)[0]
    if p <= 32 or n < 416:
        return base, INACTIVE
    proposal = select_unadjusted(x, y, task=task, seed=seed)[0]
    incoming = np.setdiff1d(proposal, base)
    outgoing = np.setdiff1d(base, proposal)
    q = len(incoming)
    assert q == len(outgoing)
    if not q:
        return base, INACTIVE

    a, b = split(n, seed)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, 8, replace=False)
    anchors = np.intersect1d(base, peers)
    assert len(anchors) and np.isin(anchors, proposal).all()
    design = x[:, np.r_[anchors, incoming, outgoing]]
    if sparse.issparse(design):
        design = design.toarray()
    if task == "classification":
        labels = np.unique(y[np.r_[a, b]])
        target = (y[:, None] == labels).astype(float)
    else:
        target = y[:, None]
    vote, ab = gains(design, target, a, b, len(anchors))
    _, ba = gains(design, target, b, a, len(anchors))
    new = np.lexsort((incoming, -vote[:q]))
    old = np.lexsort((-outgoing, vote[q:]))

    def passes(score):
        return score[new] > np.maximum(score[q + old], 0.)

    forward, backward = passes(ab), passes(ba)
    keep = forward & backward
    if trace is not None:
        trace.update(base=base, proposed=proposal, incoming=incoming[new], outgoing=outgoing[old],
                     forward=forward, backward=backward)
    accepted = int(keep.sum())
    support = np.union1d(np.setdiff1d(base, outgoing[old[keep]]), incoming[new[keep]])
    return support, (q, q, accepted, q - accepted, len(b))


def check(x, y, task, seed=2027):
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    original = [a.copy() for a in buffers]
    expected, counters = reference(x, y, task, seed)
    for _ in range(2):
        cols, info = selector.select_v8(x, y, task=task, seed=seed)
        np.testing.assert_array_equal(cols, expected)
        assert tuple(info[key] for key in COUNTS) == counters
        assert info["width"] == len(expected)
    for a, b in zip(buffers, original):
        np.testing.assert_array_equal(a, b)
    return counters


@pytest.mark.parametrize("n,seed", [(416, 0), (563, 1129), (768, 3469), (769, 2027), (18131, 2**34+5)])
def test_disjoint_validation_sample(n, seed):
    fit, expected = split(n, seed)
    original = fit.copy()
    actual = selector.validation_rows(fit, n, seed)
    np.testing.assert_array_equal(fit, original)
    np.testing.assert_array_equal(actual, expected)
    assert len(actual) == min(n - 384, 384)
    assert not np.intersect1d(fit, actual).size
    assert np.all(np.diff(actual) > 0)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("n,seed", [(416, 1129), (563, 2027), (1057, 3469)])
def test_two_way_votes(task, n, seed):
    x, y = redundant(task, n)
    buf = np.empty((n, 2 * x.shape[1]))
    buf[:, ::2] = x
    for data in (buf[:, ::2], sparse.csr_matrix(x)):
        counts = check(data, y, task, seed)
        if n == 563:
            assert counts[0] > 0


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_repeated_fold_preserves_all_proposals(task):
    # Mirror a known discovery sample exactly. Both corrections are then
    # evaluated on identical data and the residual vote order must persist.
    x, y = redundant(task)
    original, _ = split(len(y), 2027)
    a, b = split(768, 2027)
    xx, yy = np.empty((768, x.shape[1])), np.empty(768, dtype=y.dtype)
    xx[a] = xx[b] = x[original]
    yy[a] = yy[b] = y[original]
    proposed, checked, accepted, rejected, size = check(xx, yy, task)
    assert proposed == checked == accepted > 0
    assert not rejected and size == 384


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_constant_validation_fold_has_no_positive_reverse_gain(task):
    x, y = redundant(task)
    _, b = split(len(y), 2027)
    # A class present only in the second fold must not disappear when encoding.
    y[b] = 9999
    x[b] = 3.
    proposed, checked, accepted, rejected, size = check(x, y, task)
    assert proposed == checked == rejected > 0
    assert not accepted and size == len(b)


def test_shifted_sparse_and_integer_designs():
    x, y = redundant("regression")
    check(np.rint(100*x).astype(np.int32), y, "regression")
    x[:, :32] += 2.e9
    for data in (np.asfortranarray(x), sparse.csr_matrix(x)):
        assert check(data, y, "regression")[0] > 0


def test_fallback_and_empty_proposal():
    x, y = redundant("regression")
    assert check(x[:415], y[:415], "regression") == INACTIVE
    assert check(x[:, :32], y, "regression") == INACTIVE
    assert check(x, np.ones(len(x)), "regression") == INACTIVE
