"""Independent NumPy reconstruction of V9's signed consensus and exchanges."""
from itertools import combinations

import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import moments
from research.consensus_peer.selector import DEFAULT_PENALTY, DEFAULT_RHO, select_v9
from research.fused_peer.selector import prepare, select_v4
from research.residual_peer.selector import select_unadjusted


def response(y, m, task, seed):
    rows = np.arange(m, dtype=np.int64)
    if len(y) > m:
        prepare().sample_rows(len(y), m, seed, rows.ctypes.data)
    target = y[rows]
    if task == "classification":
        labels, codes = np.unique(target, return_inverse=True)
        target = np.eye(len(labels))[codes]
    else:
        target = target.astype(float)[:, None]
        target -= target[0].copy()
        target /= target.std()
    return target - target.mean(axis=0)


def reference(x, y, task, seed, rho=DEFAULT_RHO, penalty=DEFAULT_PENALTY, trace=None):
    """Use V4 only for the starting support, sampled rows and incumbent vote order."""
    base, info = select_v4(x, y, task=task, seed=seed)
    k, p, m = len(base), x.shape[1], info["sketch_size"]
    if p <= 32 or m < 2 or k < 3 or k == p:
        return base, dict(adaptive=0, exchanged=0)
    diag = m + np.sqrt(m)
    scaled, _, marginal, rank, _ = moments(x, y, task, seed, support=base)
    z = scaled.T * np.sqrt(diag)
    top = base[np.lexsort((base, -rank[base]))[:8]]
    correlation = z[:, top].T @ z[:, top[0]] / m
    keep = abs(correlation) >= rho
    anchors = top[keep]
    if len(anchors) < 3:
        cols = select_unadjusted(x, y, task=task, seed=seed)[0]
        return cols, dict(adaptive=0, exchanged=len(np.setdiff1d(cols, base)))

    w = z[:, anchors] @ np.sign(correlation[keep])
    w -= w.mean()
    w *= np.sqrt(m) / np.linalg.norm(w)
    target = response(y, m, task, seed)
    # Refit by augmented least squares, independent of any closed-form update.
    design = np.r_[w, m**.25][:, None]
    rhs = np.pad(target, ((0, 1), (0, 0)))
    residual = target - w[:, None] @ np.linalg.lstsq(design, rhs, rcond=None)[0]
    gain = np.sum((z.T @ residual)**2, axis=1) / diag
    margin = (1 + penalty*np.log1p(p-k)) * m*np.sum(residual**2) / ((m-1)*diag)
    candidates = base[(base != top[0]) & (abs(z[:, base].T @ w / m) >= rho)]
    outside = np.setdiff1d(np.arange(p), base)
    budget = min(k // 2, p-k, len(candidates))
    if trace is not None:
        trace.update(base=base, gain=gain, marginal=marginal, margin=margin, candidates=candidates,
                     outside=outside, budget=budget)
    add = outside[np.lexsort((outside, -gain[outside]))[:budget]]
    drop = candidates[np.lexsort((-candidates, gain[candidates]))[:budget]]
    accepted = gain[add] > gain[drop] + margin
    cols = np.union1d(np.setdiff1d(base, drop[accepted]), add[accepted])
    return cols, dict(adaptive=1, anchor_ids=tuple(anchors), budget=budget, exchanged=int(accepted.sum()))


def check(x, y, task="regression", seed=1129):
    cols, counts = reference(x, y, task, seed, rho=.9, penalty=1.)
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    original = [a.copy() for a in buffers]
    for _ in range(2):
        chosen, info = select_v9(x, y, task=task, seed=seed, rho=.9, penalty=1.)
        np.testing.assert_array_equal(chosen, cols)
        for key, expected in counts.items():
            np.testing.assert_array_equal(info[key], expected)
        assert 0 <= info["exchanged"] <= info["budget"] <= min(len(cols), x.shape[1]-len(cols))
    for a, b in zip(buffers, original):
        np.testing.assert_array_equal(a, b)
    return cols, counts


def proxies(task, n):
    rng = np.random.default_rng(693)
    strong, weak, noise = rng.normal(size=(3, n))
    x = rng.normal(size=(n, 96))
    signs = 1 - 2*(np.arange(24) % 2)
    x[:, :24] = strong[:, None]*signs + .04*x[:, :24]
    x[:, 24] = weak - .62*strong
    x[np.abs(x) < .3] = 0.
    x[:, -1] = 0.
    y = strong + .62*weak + .2*noise
    if task == "classification":
        y = np.digitize(y, [-.3, .6])*300
    return x, y


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("n,seed", [(217, 1129), (621, 2027)])
def test_signed_proxies_and_weak_signal(task, n, seed):
    x, y = proxies(task, n)
    for data in (np.asfortranarray(x), sparse.csr_matrix(x)):
        cols, info = check(data, y, task, seed)
        assert info["adaptive"] and info["exchanged"] > 0
        assert {j % 2 for j in info["anchor_ids"]} == {0, 1}
        assert 24 in cols and info["anchor_ids"][0] in cols


def test_shifted_dense_and_sparse():
    x, y = proxies("regression", 621)
    x[:, :24] += 2.e9
    for data in (x, sparse.csr_matrix(x)):
        cols, info = check(data, y, seed=2027)
        assert info["adaptive"] and 24 in cols


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_parameters_and_exchange(task):
    x, y = proxies(task, 621)
    for data in (x, sparse.csr_matrix(x)):
        expected, counts = reference(data, y, task, 2027)
        chosen, info = select_v9(data, y, task=task, seed=2027)
        np.testing.assert_array_equal(chosen, expected)
        assert info["adaptive"] and info["exchanged"] > 0
        assert all(info[key] == value for key, value in counts.items())


def test_exhaustive_fixed_width_optimum():
    # Four orthogonal sign patterns, two useful columns with zero marginal signal.
    a, b, c, d = (1. - 2.*((np.arange(256) >> i) % 2) for i in range(4))
    x = np.zeros((len(a), 36))
    x[:, :4] = a[:, None]
    x[:, 4], x[:, 5], x[:, 6] = b-.5*a, c-.4*a, d
    y = a + .5*b + .4*c
    trace = {}
    reference(x, y, "regression", 1129, trace=trace)
    chosen, info = select_v9(x, y, task="regression")
    assert info["budget"] == info["exchanged"] == 2
    base = set(trace["base"])

    def objective(cols):
        return sum(trace["gain"][j] for j in cols) - trace["margin"] * len(cols - base)

    best = max(objective(base.difference(drop).union(add))
               for size in range(trace["budget"] + 1)
               for drop in combinations(trace["candidates"], size)
               for add in combinations(trace["outside"], size))
    assert objective(set(chosen)) == pytest.approx(best)
    # Of the four identical signals, only column 3 was a sampled peer. It
    # excludes itself from voting and gets the top initial score. Protect it.
    assert info["anchor_ids"][0] == 3
    np.testing.assert_array_equal(chosen, [0, 3, 4, 5])


def test_tied_votes_keep_first_and_prefer_low_ids():
    strong, weak = np.tile([[1., -1., 1., -1.], [1., 1., -1., -1.]], 64)
    x = np.zeros((256, 64))
    x[:, :3] = strong[:, None]
    x[:, 3:5] = (weak - strong/2)[:, None]
    cols, info = check(x, strong + weak/2)
    assert info["anchor_ids"] == (0, 1, 2) and info["budget"] == 1
    np.testing.assert_array_equal(cols, [0, 1, 3])
    x[:, 3:5] = 0.
    cols, info = check(x, strong)
    assert info["adaptive"] and info["exchanged"] == 0
    np.testing.assert_array_equal(cols, [0, 1, 2])


def test_fallback_preserves_nontrivial_v6_exchanges():
    rng = np.random.default_rng(653)
    a, b, noise = rng.normal(size=(3, 563))
    x = rng.normal(size=(563, 96))
    x[:, :32] = a[:, None] + .5*x[:, :32]
    x[:, 32:40] += b[:, None]
    _, info = check(x, a + .38*b + .35*noise)
    assert not info["adaptive"] and info["exchanged"] > 0


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_narrow_constant_and_single_active(p):
    x, y = proxies("regression", 219)
    if p <= 32:
        assert not check(x[:, :p], y)[1]["adaptive"]
    cols, info = check(x[:, :p], np.ones(len(x)))
    np.testing.assert_array_equal(cols, np.arange(p))
    assert not info["adaptive"]
    x[:, 1:] = 0.
    cols, info = check(x[:, :p], x[:, 0])
    np.testing.assert_array_equal(cols, [0])
    assert not info["adaptive"]
