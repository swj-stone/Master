"""Verify the V10 path by refitting small ridge regressions on the training sketch."""
import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import moments
from research.consensus_peer.test_selector import proxies, response
from research.fused_peer.selector import select_v4
from research.guarded_peer.selector import DEFAULT_PENALTY, DEFAULT_RHO, select_v10
from research.residual_peer.selector import select_unadjusted


def reference(x, y, task, seed, rho=DEFAULT_RHO, penalty=DEFAULT_PENALTY, trace=None):
    """Use the V4 support and tie order, but refit V10 independently of the C updates."""
    base, stats = select_v4(x, y, task=task, seed=seed)
    k, p, m = len(base), x.shape[1], stats["sketch_size"]
    swaps = []
    if trace is not None:
        trace.update(base=base, swaps=swaps)
    if p <= 32 or m < 2 or k < 3 or k == p:
        return base, dict(adaptive=0, exchanged=0)
    diag = m + np.sqrt(m)
    scaled, _, _, rank, _ = moments(x, y, task, seed, support=base)
    z = scaled.T * np.sqrt(diag)
    top = base[np.lexsort((base, -rank[base]))[:8]]
    corr = z[:, top].T @ z[:, top[0]] / m
    keep = abs(corr) >= rho
    anchors = top[keep]
    if len(anchors) < 3:
        cols, prior = select_unadjusted(x, y, task=task, seed=seed)
        # V6 makes a batch exchange. Use ID order only to reconstruct its support.
        swaps.extend(zip(np.setdiff1d(base, cols), np.setdiff1d(cols, base)))
        return cols, dict(adaptive=0, exchanged=len(swaps), budget=prior["budget"])

    fixed = anchors[:(len(anchors) + 1) // 2]
    w = z[:, fixed] @ np.sign(corr[keep][:len(fixed)])
    w -= w.mean()
    w *= np.sqrt(m) / np.linalg.norm(w)
    target = response(y, m, task, seed)
    threshold = 64*np.finfo(float).eps * max(1., np.sum(target**2))
    pivots = []
    path = []

    def fitted_gains(ids):
        # The first (pooled) direction is unpenalized. Augment each pivot by
        # a private ridge coordinate, then eliminate the entire span via SVD.
        q = len(pivots)
        design = np.column_stack((w, z[:, pivots]))
        design = np.vstack((design, m**.25 * np.eye(q, q+1, k=1)))
        rhs = np.pad(np.column_stack((target, z[:, ids])), ((0, q), (0, 0)))
        residual = rhs - design @ np.linalg.lstsq(design, rhs, rcond=None)[0]
        err, columns = np.split(residual, [target.shape[1]], axis=1)
        value = np.sum((columns.T @ err)**2, axis=1) / (np.sum(columns**2, axis=0) + np.sqrt(m))
        value[value <= threshold] = 0.
        return value, np.sum(err**2)

    initial, energy = fitted_gains(np.arange(p))
    e = m * energy / ((m-1)*diag)
    fee = (1 + penalty*np.log1p(p-k))*e
    similar = abs(z.T @ w) >= rho*m
    outside = np.setdiff1d(np.arange(p), base)
    outside = outside[~similar[outside]]
    outside = outside[np.lexsort((outside, -initial[outside]))[:32]]
    free = np.setdiff1d(base, fixed)
    strong = free[initial[free] > e]
    strong = strong[np.lexsort((strong, -initial[strong]))[:8]]
    weak = free[similar[free] & (initial[free] <= e)]
    weak = weak[np.lexsort((-weak, initial[weak]))[:8]]
    budget = min(len(weak), k//2, len(outside), 8)
    screened = len(outside)
    if trace is not None:
        trace.update(fixed=fixed, pivots=pivots, path=path, noise=e, fee=fee, weak=weak,
                     strong=strong, outside=outside, initial=initial, z=z, rank=rank)

    current = initial.copy()
    selected = set(base)
    while len(swaps) < budget and len(pivots) < 8 and len(outside):
        add = min(outside, key=lambda j: (-current[j], j))
        cost = np.maximum(initial[weak], current[weak])
        viable = weak[cost <= e]
        if not len(viable):
            break
        drop = min(viable, key=lambda j: (max(initial[j], current[j]), -j))
        price = max(initial[drop], current[drop])
        if current[add] <= price + fee:
            break
        best = min(strong, key=lambda j: (-current[j], j), default=None)
        if best is not None and current[best] >= current[add]:
            pivot = best
            strong = strong[strong != pivot]
        else:
            pivot = add
            weak = weak[weak != drop]
            selected.remove(drop)
            selected.add(add)
            swaps.append((drop, add))
        path.append((pivot, add, drop, current[add], price, current[pivot]))
        pivots.append(pivot)
        if len(swaps) >= budget or len(pivots) == 8:
            break
        outside = outside[abs(z[:, outside].T @ z[:, pivot]) < .95*m]
        pool = np.r_[outside, strong, weak]
        current[pool] = fitted_gains(pool)[0]
    if trace is not None:
        trace.update(final_weak=weak, final_cost=np.maximum(initial[weak], current[weak]))
    return np.array(sorted(selected)), dict(probed=1, adaptive=1, anchors=len(anchors),
                                             anchor_ids=tuple(anchors), budget=budget,
                                             screened=screened, updates=len(pivots), exchanged=len(swaps))


def check(x, y, task="regression", seed=1129, **params):
    trace = {}
    expected, details = reference(x, y, task, seed, trace=trace, **params)
    arrays = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    before = [a.copy() for a in arrays]
    for _ in range(2):
        chosen, info = select_v10(x, y, task=task, seed=seed, **params)
        np.testing.assert_array_equal(chosen, expected)
        for key, value in details.items():
            assert info[key] == value, key
        assert info["width"] == len(trace["base"]) == len(chosen)
        assert info["exchanged"] == len(trace["swaps"])
        assert 0 <= info["exchanged"] <= info["budget"] <= min(len(chosen), x.shape[1]-len(chosen))
        if info["adaptive"]:
            assert set(trace["fixed"]) <= set(chosen)
            assert set(trace["pivots"]) <= set(chosen)
            assert info["exchanged"] <= info["updates"] <= 8
            assert info["exchanged"] <= info["screened"] <= 32
    for a, b in zip(arrays, before):
        np.testing.assert_array_equal(a, b)
    return chosen, info, trace


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("n,seed", [(217, 1129), (621, 2027)])
def test_default_signed_peers(task, n, seed):
    x, y = proxies(task, n)
    for data in (np.asfortranarray(x), sparse.csr_matrix(x)):
        chosen, info, trace = check(data, y, task, seed)
        assert info["adaptive"] and info["exchanged"] > 0
        assert 24 in chosen and 24 not in trace["base"]


def test_shifted_data():
    x, y = proxies("regression", 621)
    x[:, :24] += 2.e9
    for data in (x, sparse.csr_matrix(x)):
        chosen, info, _ = check(data, y, seed=2027)
        assert info["adaptive"] and 24 in chosen


def test_masked_duplicates_and_retained_predictor():
    # With orthogonal sources, the two complementary columns each have
    # zero marginal correlation. The incumbent d must be conditioned on first.
    a, b, c, d = (1.-2.*((np.arange(256) >> i) % 2) for i in range(4))
    x = np.zeros((len(a), 80))
    x[:, :6] = a[:, None]
    x[:, 6] = d
    x[:, 7:14] = (b-.5*a)[:, None]
    x[:, 14] = c-.4*a
    y = a + .8*d + .5*b + .4*c
    chosen, info, trace = check(x, y)
    assert trace["pivots"] == [6, 7, 14]
    assert info["exchanged"] == 2
    assert {6, 7, 14} <= set(chosen)
    assert set(range(8, 14)).isdisjoint(chosen)


def test_repricing_spares_an_initially_weak_column():
    # The effects of b and d nearly cancel in column 3 until column 4 enters.
    # Deleting 3 afterwards would lose the remaining d signal.
    a, b, c, d = (1.-2.*((np.arange(256) >> i) % 2) for i in range(4))
    x = np.zeros((256, 80))
    x[:, :3] = a[:, None]
    x[:, 3] = a-.1*b+.098*d
    x[:, 4], x[:, 5] = b-.5*a, c-.4*a
    chosen, info, trace = check(x, a+.5*b+.5*d+.4*c)
    assert info["budget"] == 2 and trace["swaps"] == [(2, 4)]
    np.testing.assert_array_equal(trace["final_weak"], [3])
    assert trace["initial"][3] < trace["noise"] < trace["final_cost"][0]
    np.testing.assert_array_equal(chosen, [0, 1, 3, 4])


def test_no_residual_signal():
    a = np.tile([1., -1.], 128)
    x = np.zeros((256, 64))
    x[:, :6] = a[:, None]
    chosen, info, _ = check(x, a)
    assert info["adaptive"] and not info["updates"]
    np.testing.assert_array_equal(chosen, np.arange(6))


def test_update_cap():
    # Nine independent hidden sources can improve the residual, but V10
    # must stop after at most eight steps.
    rng = np.random.default_rng(1704)
    cols = rng.normal(size=(256, 10))
    z = np.linalg.qr(cols - cols.mean(axis=0))[0] * 16.
    x = np.zeros((256, 96))
    x[:, :24] = z[:, :1]
    slopes = np.linspace(.35, .20, 9)
    x[:, 24:33] = z[:, 1:] - z[:, :1]*slopes
    chosen, info, _ = check(x, z[:, 0] + z[:, 1:] @ slopes, penalty=.5)
    assert info["updates"] == info["exchanged"] == info["budget"] == 8
    np.testing.assert_array_equal(chosen[chosen >= 24], np.arange(24, 32))


def test_fallback_preserves_v6_exchanges():
    rng = np.random.default_rng(653)
    a, b, noise = rng.normal(size=(3, 563))
    x = rng.normal(size=(563, 96))
    x[:, :32] = a[:, None] + .5*x[:, :32]
    x[:, 32:40] += b[:, None]
    _, info, _ = check(x, a + .38*b + .35*noise, rho=.99)
    assert not info["adaptive"] and info["exchanged"] > 0


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_bypass(p):
    x, y = proxies("regression", 219)
    if p <= 32:
        assert not check(x[:, :p], y)[1]["adaptive"]
    chosen, info, _ = check(x[:, :p], np.ones(len(x)))
    np.testing.assert_array_equal(chosen, np.arange(p))
    assert not info["adaptive"]
    x[:, 1:] = 0.
    chosen, info, _ = check(x[:, :p], x[:, 0])
    np.testing.assert_array_equal(chosen, [0])
    assert not info["adaptive"]
