"""Matched retrieval budgets and independent ridge checks for adaptive peers."""
from math import ceil, sqrt

import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import first_exchange, moments
from research.adaptive_peer.selector import select_random_peer, select_v5
from research.fused_peer.selector import select_v4


def check(x, y, task="regression", seed=1129):
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    original = [a.copy() for a in buffers]
    kw = dict(task=task, seed=seed)
    base, _ = select_v4(x, y, **kw)
    outputs, budgets = [], []
    for select in (select_v5, select_random_peer):
        cols, info = select(x, y, **kw)
        repeat, counts = select(x, y, **kw)
        np.testing.assert_array_equal(cols, repeat)
        assert 0 <= cols[0] <= cols[-1] < x.shape[1] and (np.diff(cols) > 0).all()
        assert info["width"] == len(cols) == len(base)
        keys = ("considered", "verified", "accepted", "exchanged", "bounded")
        assert all(info[k] == counts[k] >= 0 for k in keys)
        assert info["verified"] <= min(info["considered"], ceil(sqrt(x.shape[1])))
        assert info["bounded"] + info["accepted"] <= info["verified"]
        assert info["exchanged"] == len(np.setdiff1d(cols, base)) <= 2 * info["accepted"]
        budgets.append((info["considered"], info["verified"]))
        outputs.append(cols)
    assert budgets[0] == budgets[1]
    for a, b in zip(buffers, original):
        np.testing.assert_array_equal(a, b)
    return base, *outputs


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_strided_and_sparse(task):
    rng = np.random.default_rng(865)
    x = rng.normal(size=(806, 258)).astype(np.float32)
    x[np.abs(x) < 1.] = 0.
    x = x[::-1, ::-2]
    y = (rng.integers(0, 4, 806) if task == "classification" else rng.normal(size=806))[::-1]
    check(x, y, task)
    check(sparse.csr_matrix(x), y, task)


@pytest.mark.parametrize("p", [1, 32, 33, 128])
def test_no_signal_does_not_exchange(p):
    x = np.random.default_rng(31).normal(size=(48, p))
    for cols in check(x, np.ones(len(x))):
        np.testing.assert_array_equal(cols, np.arange(p))


def test_pair_exchange_and_offset_invariance():
    # Two weak columns sharing a much larger nuisance. The three distractors
    # have stronger marginal gains but none matches the pair's joint gain.
    raw = np.random.default_rng(315).normal(size=(384, 65))
    z, _ = np.linalg.qr(raw - raw.mean(axis=0))
    x = np.column_stack((z[:, :2] + 10*z[:, 2:3], z[:, 3:]))
    y = z[:, 0] - z[:, 1] + z[:, 3:6] @ [.25, .14, .12]
    n = len(x)
    target = (y-y.mean()) / y.std()
    design = (x-x.mean(axis=0)) / x.std(axis=0)

    def gain(*ids):
        a = np.vstack((design[:, ids], n**.25 * np.eye(len(ids))))
        b = np.pad(target, (0, len(ids)))
        return target @ target - np.linalg.lstsq(a, b, rcond=None)[1].sum()

    g = [gain(i) for i in range(5)]
    noise = n**2 / ((n-1)*(n+sqrt(n)))
    credit = min(g[:2]) + (gain(0, 1) - sum(g[:2])) / 2 - noise
    assert max(g[:2]) < min(g[2:]) < max(g[2:]) < credit
    recovered = []
    for seed in (4, 1129, 2027, 3469):
        base, cols, _ = check(x, y, seed=seed)
        np.testing.assert_array_equal(base, [2, 3, 4])
        if not np.array_equal(base, cols):
            np.testing.assert_array_equal(cols, [0, 1, 2])
            recovered.append(seed)
    assert recovered
    shifted = x.copy()
    shifted[:, :2] += 7.e6
    for data in (shifted, sparse.csr_matrix(shifted)):
        _, cols, _ = check(data, y, seed=recovered[0])
        np.testing.assert_array_equal(cols, [0, 1, 2])
        details = moments(data, y, "regression", recovered[0])
        expected, pair, value = first_exchange(*details, base, block=7)
        np.testing.assert_array_equal(expected, cols)
        assert pair == (0, 1)
        assert value == pytest.approx(credit, rel=1.e-6)


def test_offline_scan_protects_pair_member_and_requires_two_slots():
    # In scaled coordinates g_a = g_b = 1, r = .5, <u_a,u_b> = -1.
    # Their joint gain is 4 and credit is 1.75. One retained partner
    # cannot displace itself, so a 2.0 incumbent can block the exchange.
    z = np.array([[1., 0.], [.5, .5], [.5, .5], [0., 0.], [0., 0.]])
    u = np.array([[1.], [-1.], [-1.], [0.], [0.]])
    g = u[:, 0]**2
    for support, scores, expected in [
            ([1, 3], [0., 1., 0., 2., 0.], [1, 3]),
            ([1, 3], [0., 2., 0., 1., 0.], [0, 1]),
            ([1, 2], [0., 1., 2., 0., 0.], [0, 2]),
            ([2, 3], [0., 0., 1., 1.75, 0.], [2, 3]),
            ([3, 4], [0., 0., 0., 1., 2.], [3, 4]),
            ([3, 4], [0., 0., 0., 1., 1.7], [0, 1])]:
        cols, _, value = first_exchange(z, u, g, np.array(scores), .25, np.array(support), block=1)
        assert value == (1.75 if expected != support else 0.)
        np.testing.assert_array_equal(cols, expected)
