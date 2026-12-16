"""Independent V11 replay. Refit each removal and replacement by augmented least squares."""
import numpy as np
import pytest
from scipy import sparse

from research.consensus_peer.test_selector import proxies, response
from research.guarded_peer.selector import select_v10
from research.guarded_peer.stress import contrast
from research.guarded_peer.test_selector import reference as original
from research.substitute_peer.selector import DEFAULT_LIMIT, DEFAULT_PENALTY, DEFAULT_RHO, select_v11


def reference(x, y, task, seed, rho=DEFAULT_RHO, penalty=DEFAULT_PENALTY, limit=DEFAULT_LIMIT,
              trace=None):
    """Retain the original V10 trace and append the independently refitted V11 path."""
    if trace is None:
        trace = {}
    prior, stats = original(x, y, task, seed, rho=rho, penalty=penalty, trace=trace)
    stats.update(attempted=0, replaced=0)
    swaps, log = trace["swaps"].copy(), []
    trace.update(swaps11=swaps, log11=log, local=np.empty(0, dtype=np.int64),
                 eligible=np.empty(0, dtype=np.int64))
    if not stats["adaptive"] or stats["budget"] or not stats["screened"]:
        return prior, stats
    stats["attempted"] = 1
    outside, initial = trace["outside"], trace["initial"]
    if initial[outside[0]] <= trace["fee"]:
        return prior, stats
    z, base, fixed = trace["z"], trace["base"], trace["fixed"]
    m = len(z)
    w = z[:, fixed] @ np.sign(z[:, fixed].T @ z[:, fixed[0]])
    w -= w.mean()
    w /= np.linalg.norm(w)
    correlation = abs(z.T @ w) / np.sqrt(m)
    free = np.setdiff1d(base, fixed)
    pool = free[correlation[free] >= rho]
    if not len(pool):
        return prior, stats
    eligible = pool[np.lexsort((pool, -correlation[pool]))[:12]]
    other = free[(correlation[free] < rho) & (initial[free] > trace["noise"])]
    protected = other[np.lexsort((other, -initial[other]))[:4]]
    local = np.r_[eligible, protected]
    trace.update(local=local, eligible=eligible)
    budget = min(len(base)//2, 8, len(eligible), len(outside))
    stats.update(replaced=1, budget=budget)
    target = response(y, m, task, seed)
    tolerance = 1.e-10 * max(1., np.sum(target**2))
    residual = target - np.outer(w, w @ target)
    columns = z - np.outer(w, w @ z)

    def loss(ids, rhs=residual):
        # Fresh SVD even when only one column changes. No Schur updates or
        # inverse-diagonal identities are shared with the timed selector.
        a = np.vstack((columns[:, ids], m**.25*np.eye(len(ids))))
        b = np.pad(rhs, ((0, len(ids)), (0, 0)))
        err = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        return np.sum(err**2)

    current = list(local)
    selected = set(base)
    while len(swaps) < budget:
        candidates = [j for j in outside if j not in selected
                      and np.max(abs(z[:, current].T @ z[:, j])) < .95*m]
        if not candidates:
            break
        baseline = loss(current)
        best = None
        for drop in eligible:
            if drop not in selected:
                continue
            kept = [j for j in current if j != drop]
            deletion = loss(kept) - baseline
            fraction = loss(kept, columns[:, [drop]]) / m
            if deletion > trace["noise"] or fraction > limit:
                continue
            for add in candidates:
                gain = baseline - loss([*kept, add])
                if gain <= trace["fee"]:
                    continue
                if (best is None or gain > best[2]+tolerance or
                        (abs(gain-best[2]) <= tolerance and (add, -drop) < (best[1], -best[0]))):
                    best = drop, add, gain, deletion, fraction
        if best is None:
            break
        drop, add = best[:2]
        log.append(best)
        swaps.append((drop, add))
        current[current.index(drop)] = add
        selected.remove(drop)
        selected.add(add)
    stats.update(updates=len(swaps), exchanged=len(swaps))
    return np.array(sorted(selected), dtype=np.int64), stats


def check(x, y, task="regression", seed=1129, **params):
    trace = {}
    expected, stats = reference(x, y, task, seed, trace=trace, **params)
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    originals = [b.copy() for b in buffers]
    for _ in range(2):
        cols, info = select_v11(x, y, task=task, seed=seed, **params)
        np.testing.assert_array_equal(cols, expected)
        for field, value in stats.items():
            assert info[field] == value, field
        assert len(cols) == info["width"] == len(trace["base"])
        assert len(trace["swaps11"]) == info["exchanged"] <= info["budget"]
        assert 0 <= info["replaced"] <= info["attempted"] <= info["adaptive"]
        if info["replaced"]:
            assert info["updates"] == len(trace["log11"]) <= info["budget"] <= 8
            assert set(trace["fixed"]) <= set(cols)
            for drop, add, gain, deletion, fraction in trace["log11"]:
                assert drop in trace["eligible"] and add in trace["outside"]
                assert gain > trace["fee"] and deletion <= trace["noise"]
                assert fraction <= params.get("limit", DEFAULT_LIMIT)
    for buf, old in zip(buffers, originals):
        np.testing.assert_array_equal(buf, old)
    return cols, info, trace


def tied_copies():
    # Two protected contrasts, repeated incumbent columns, five copies of
    # one hidden source and a second independent hidden source.
    a, b, c, d, e = (1.-2.*((np.arange(256) >> j) % 2) for j in range(5))
    x = np.zeros((256, 80))
    x[:, 0], x[:, 1] = a+.12*b, a+.12*c
    x[:, 2:16] = a[:, None]
    x[:, 16:21] = (d-.4*a)[:, None]
    x[:, 21] = e-.3*a
    return x, a+.18*(b+c)+.4*d+.3*e


def test_ties_and_repeated_incoming():
    x, y = tied_copies()
    cols, info, trace = check(x, y, limit=.10)
    assert info["replaced"] and info["exchanged"] == 2
    assert trace["swaps11"] == [(15, 16), (13, 21)]
    assert {0, 1, 16, 21} <= set(cols)
    assert set(range(17, 21)).isdisjoint(cols)


def test_reconstruction_cost_veto():
    x, y = tied_copies()
    cols, info, trace = check(x, y, limit=1.e-5)
    assert info["replaced"] and info["budget"] > 0 and not info["exchanged"]
    np.testing.assert_array_equal(cols, trace["base"])


def test_no_incoming_above_fee():
    x, y = tied_copies()
    cols, info, trace = check(x, y, penalty=1.e6)
    assert info["attempted"] and not info["replaced"]
    np.testing.assert_array_equal(cols, trace["base"])


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("direction", ["aligned", "opposing"])
def test_known_contrasts(task, direction):
    seed = 879002 if task == "classification" else 879001
    _, _, x, y, kind = next(row for row in contrast(seed) if row[:2] == (direction, task))
    cols, info, trace = check(x[:768], y[:768], task, seed)
    assert {1, 2} <= set(kind[cols])
    if direction == "aligned":
        assert info["attempted"] and info["replaced"]
    else:
        assert not info["attempted"] and trace["swaps"] == trace["swaps11"]


@pytest.mark.parametrize("csr", [True, False])
def test_shifted_columns(csr):
    x, y = tied_copies()
    x[:, :16] += 2.e9
    x[:, 3:14:2] *= -1
    data = sparse.csr_matrix(x) if csr else np.asfortranarray(x)
    cols, info, _ = check(data, y, limit=.10)
    assert info["replaced"] and {16, 21} <= set(cols)


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_unchanged_routes(p):
    x, y = proxies("regression", 219)
    for target in (y, np.ones(len(y))):
        data = x[:, :p]
        cols, info, _ = check(data, target)
        old, previous = select_v10(data, target, task="regression")
        assert not info["attempted"]
        np.testing.assert_array_equal(cols, old)
        for field in ("anchors", "adaptive", "exchanged", "screened", "updates", "budget"):
            assert info[field] == previous[field]


def test_original_v6_fallback():
    rng = np.random.default_rng(653)
    a, b, noise = rng.normal(size=(3, 563))
    x = rng.normal(size=(563, 96))
    x[:, :32] = a[:, None] + .5*x[:, :32]
    x[:, 32:40] += b[:, None]
    _, info, _ = check(x, a + .38*b + .35*noise, rho=.99)
    assert not info["attempted"] and not info["adaptive"] and info["exchanged"] > 0
