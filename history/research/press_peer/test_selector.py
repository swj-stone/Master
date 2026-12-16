"""Independent row deletion tests for V13's paired PRESS diagnostics."""
import numpy as np
import pytest
from scipy import sparse

from research.fused_peer.selector import select_v4
from research.press_peer.selector import COUNTERS, select_v13
from research.substitute_peer.test_selector import tied_copies
from research.vote_peer.selector import select_v12


def loo_losses(x, y):
    """Refit every fold with a free intercept, fixed full-sketch scales and penalty."""
    n, p = x.shape
    x = x - x[0]
    x -= x.mean(axis=0)
    std = x.std(axis=0)
    x = np.divide(x, std, out=np.zeros_like(x), where=std > 0.)
    design = np.column_stack((np.ones(n), x))
    # Extra rows penalize slopes by sqrt(n) in the squared-error objective.
    penalty = n**.25 * np.eye(p, p+1, k=1)
    rhs = np.zeros((p, y.shape[1]))
    losses = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        a = np.vstack((design[keep], penalty))
        b = np.vstack((y[keep], rhs))
        beta = np.linalg.lstsq(a, b, rcond=None)[0]
        losses[i] = np.sum((y[i] - design[i] @ beta)**2)
    return losses


def literal(x, y, task, trace):
    rows = trace["validation"]
    data = x[rows]
    data = data.toarray() if sparse.issparse(data) else data
    response = y[rows]
    if task == "classification":
        labels, ids = np.unique(response, return_inverse=True)
        target = np.eye(len(labels))[ids]
    else:
        target = ((response-response.mean())/response.std())[:, None]
    context = trace["context"]
    base = loo_losses(data[:, context], target)
    diagnostics = []
    for d, a in zip(trace["removed"], trace["incoming"]):
        old = loo_losses(data[:, np.r_[context, d]], target)
        new = loo_losses(data[:, np.r_[context, a]], target)
        diagnostics.append([value for diff in (old-new, base-new)
                            for value in (diff.sum(), np.sqrt(len(diff))*diff.std(ddof=1))])
    return np.array(diagnostics)


def verify(x, y, task, *, margin=1., reuse=False, **kwargs):
    trace = {}
    opts = dict(task=task, margin=margin, reuse=reuse, **kwargs)
    arrays = (x.data, x.indptr, x.indices, y) if sparse.issparse(x) else (x, y)
    saved = [a.copy() for a in arrays]
    chosen, info = select_v13(x, y, trace=trace, **opts)
    assert info["proposed"] > 0
    assert info["proposed"] == info["base_swaps"] + info["generated"]
    base = select_v4(x, y, task=task)[0]
    previous = select_v12(x, y, task=task)[0]
    np.testing.assert_array_equal(base, trace["base"])
    removed, incoming = trace["removed"], trace["incoming"]
    assert len(np.unique(removed)) == len(np.unique(incoming)) == info["proposed"]
    assert np.isin(removed, base).all() and not np.isin(incoming, base).any()
    assert np.isin(trace["context"], np.setdiff1d(base, removed)).all()
    if info["base_swaps"]:
        np.testing.assert_array_equal(np.setdiff1d(previous, base), np.sort(incoming))
        np.testing.assert_array_equal(np.setdiff1d(base, previous), np.sort(removed))
    else:
        np.testing.assert_array_equal(previous, base)
    rows, validation = trace["rows"], trace["validation"]
    assert len(np.unique(validation)) == len(validation) == info["n_validation"]
    if info["fresh"]:
        assert len(np.intersect1d(rows, validation)) == 0
        assert len(validation) == min(384, len(y)-len(rows))
    else:
        np.testing.assert_array_equal(rows, validation)
    ref = literal(x, y, task, trace)
    np.testing.assert_allclose(trace["diagnostics"], ref, rtol=1.e-9, atol=1.e-9)
    mask = np.all(ref[:, ::2] > 1.e-10*len(validation) + margin*ref[:, 1::2], axis=1)
    expected = np.union1d(np.setdiff1d(base, removed[mask]), incoming[mask])
    np.testing.assert_array_equal(chosen, expected)
    assert info["accepted"] == mask.sum() and len(chosen) == len(base) == info["width"]
    direct, again = select_v13(x, y, **opts)
    np.testing.assert_array_equal(chosen, direct)
    assert info == again
    for a, b in zip(arrays, saved):
        np.testing.assert_array_equal(a, b)
    return info


def signed(n):
    x, y = tied_copies()
    sample = np.random.default_rng(5051).integers(len(y), size=n)
    x = x[sample]
    x[:, [3, 5, 9, 17, 19]] *= -1
    return x, y[sample]


@pytest.mark.parametrize("margin", [0., 1., 1.e6])
def test_signed_repeated_measurements(margin):
    x, y = signed(256)
    info = verify(np.asfortranarray(x), y, "regression", margin=margin)
    assert info["base_swaps"] == 2 and not info["fresh"]
    assert info["accepted"] == (0 if margin > 1. else 2)


@pytest.mark.parametrize("thresholds", [[0.], [-.82, .82]])
@pytest.mark.parametrize("reuse", [True, False])
def test_classification_at_minimum_validation_size(thresholds, reuse):
    x, y = signed(448)
    labels = np.array(["low", "middle", "high"])[np.digitize(y, thresholds)]
    info = verify(x, labels, "classification", reuse=reuse)
    assert info["fresh"] == int(not reuse)
    assert info["n_validation"] == (384 if reuse else 64)


@pytest.mark.parametrize("csr", [True, False])
@pytest.mark.parametrize("thresholds", [[], [-2.], [-2., 2.]])
def test_wide_proposals(csr, thresholds):
    rng = np.random.default_rng(3511)
    x = rng.normal(size=(480, 1024))
    y = x[:, :24].sum(axis=1) + rng.normal(size=len(x))
    if csr:
        x = sparse.csr_matrix(x * (abs(x) > 1.45))
    task = "classification" if thresholds else "regression"
    if thresholds:
        y = np.digitize(y, thresholds)
    info = verify(x, y, task, cap=2, wide=1024)
    assert info["wide"] and info["fresh"] and 0 < info["generated"] <= 2
    original, control = select_v13(x, y, task=task, wide=0)
    assert not control["wide"] and not control["proposed"]
    np.testing.assert_array_equal(original, select_v12(x, y, task=task)[0])


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_no_proposals(p):
    x = np.random.default_rng(507).normal(size=(470, p))
    y = np.ones(len(x))
    trace = {}
    chosen, info = select_v13(x, y, task="regression", trace=trace)
    assert not trace and all(not info[key] for key in COUNTERS)
    np.testing.assert_array_equal(chosen, select_v4(x, y, task="regression")[0])


@pytest.mark.parametrize("kw", [dict(margin=-1.), dict(margin=np.nan), dict(wide=-1),
                                dict(cap=0), dict(cap=33), dict(cap=1.5)])
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        select_v13(*tied_copies(), task="regression", **kw)
