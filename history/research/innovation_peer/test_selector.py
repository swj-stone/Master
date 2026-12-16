"""Independent V7 reference using explicit augmented least-squares refits."""
import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import moments
from research.fused_peer.selector import prepare, select_v4
from research.innovation_peer.selector import select_v7


COUNTS = ("activated", "budget", "exchanged", "anchors", "updates")
INACTIVE = (0, 0, 0, 0, 0)


def positions(length, limit, seed):
    result = np.empty(min(length, limit), dtype=np.int64)
    prepare().sample_rows(length, len(result), int(seed), result.ctypes.data)
    return result


def gate(z, support, pivot, seed):
    others = support[support != pivot]
    sample = others[positions(len(others), 16, int(seed) ^ 0x9372dfa3429f730b)]
    rows = positions(len(z), 64, int(seed) ^ 0x7d68dfe23b0a9cb1)
    block = z[np.ix_(rows, np.r_[pivot, sample])]
    block -= block[:1].copy()
    block -= block.mean(axis=0)
    norms = np.linalg.norm(block, axis=0)
    block /= np.where(norms > 0., norms, 1.)
    corr = block[:, 0] @ block[:, 1:]
    return corr @ corr > max(1., len(sample) / 4) or np.count_nonzero(abs(corr) >= .9) >= 2


def reference(x, y, task, seed, trail=None):
    """Use V4 only for its initial selection, initial ranking and sampled rows."""
    base, info = select_v4(x, y, task=task, seed=seed)
    k, p = len(base), x.shape[1]
    if p <= 32 or k < 3 or k == p:
        return base, INACTIVE
    m = info["sketch_size"]
    diag = m + np.sqrt(m)
    scaled, _, _, rank, _ = moments(x, y, task, seed, support=base)
    z = scaled.T * np.sqrt(diag)
    pivot = base[np.argmax(rank[base])]
    if not gate(z, base, pivot, seed):
        return base, INACTIVE

    rows = np.arange(m, dtype=np.int64)
    if len(y) > m:
        prepare().sample_rows(len(y), m, seed, rows.ctypes.data)
    target = y[rows].astype(float)
    if task == "classification":
        labels, ids = np.unique(target, return_inverse=True)
        target = np.eye(len(labels))[ids]
    else:
        target = (target / target.std())[:, None]
    target -= target.mean(axis=0)

    def loss(indices):
        # Explicitly refit every candidate, independent of the native update.
        n = len(indices)
        design = np.vstack((z[:, indices], m**.25 * np.eye(n)))
        response = np.pad(target, ((0, n), (0, 0)))
        beta = np.linalg.lstsq(design, response, rcond=None)[0]
        return np.sum((response - design @ beta)**2)

    selected = set(base)
    removed, path = set(), []
    budget = min(k // 2, p-k, 8)
    for _ in range(min(8, k-1)):
        path.append(pivot)
        current = loss(path)
        theta = (1 + np.log1p((p-k)/8)) * m * current / ((m-1)*diag)
        gain = {j: current - loss([*path, j]) for j in range(p)
                if j not in removed and j not in path}
        pivot = max(gain, key=lambda j: (gain[j], -j))
        if gain[pivot] <= theta:
            break
        if pivot in selected:
            continue
        weakest = min(selected.difference(path), key=lambda j: (gain[j], -j))
        if gain[pivot] <= gain[weakest] + theta:
            break
        selected.remove(weakest)
        removed.add(weakest)
        selected.add(pivot)
        if trail is not None:
            trail.append((weakest, pivot, gain[pivot] - gain[weakest], theta))
        if len(removed) == budget:
            break
    anchors = len(set(base).intersection(path))
    return np.array(sorted(selected)), (1, budget, len(removed), anchors, len(path))


def check(x, y, task="regression", seed=1129):
    expected, counts = reference(x, y, task, seed)
    arrays = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    before = [a.copy() for a in arrays]
    for _ in range(2):
        cols, info = select_v7(x, y, task=task, seed=seed)
        np.testing.assert_array_equal(cols, expected)
        assert tuple(info[key] for key in COUNTS) == counts
        assert info["width"] == len(cols)
    for a, b in zip(arrays, before):
        np.testing.assert_array_equal(a, b)
    return expected, counts


def redundant(n):
    rng = np.random.default_rng(2718)
    strong, a, b, noise = rng.normal(size=(4, n))
    x = rng.normal(size=(n, 80))
    x[:, :24] = strong[:, None] + .06*x[:, :24]
    # These columns have weak marginal associations despite substantial
    # conditional effects given a proxy for the shared signal.
    x[:, 24] = a - .52*strong
    x[:, 25] = b - .38*strong
    x[abs(x) < .35] = 0.
    x[:, -1] = 0.
    return x, strong + .52*a + .38*b + .25*noise


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("n,seed", [(217, 1129), (601, 2027)])
def test_sequential_refits(task, n, seed):
    x, y = redundant(n)
    if task == "classification":
        y = np.digitize(y, [-.7, .5]) * 300
    for data in (np.asfortranarray(x), sparse.csr_matrix(x)):
        _, (active, limit, changed, anchors, updates) = check(data, y, task, seed)
        assert active and 0 < changed <= limit and 0 < anchors < updates <= 8


def test_shifted_dense_and_sparse():
    x, y = redundant(517)
    x[:, :24] += 2.e9
    for data in (x, sparse.csr_matrix(x)):
        _, counts = check(data, y)
        assert counts[0] and counts[2] > 0


@pytest.mark.parametrize("p", [1, 32, 33, 128])
def test_no_signal(p):
    x = np.random.default_rng(3809).standard_normal((296, p))
    cols, counts = check(x, np.ones(len(x)))
    np.testing.assert_array_equal(cols, np.arange(p))
    assert counts == INACTIVE


def test_no_gate():
    x, y = redundant(384)
    assert check(x[:, :32], y)[1] == INACTIVE
    x = np.random.default_rng(999).normal(size=(384, 99))
    assert check(x[:, ::-1], x[:, :40].sum(axis=1))[1] == INACTIVE
    x[:, 1:] = 0.
    assert check(x, x[:, 0])[1] == INACTIVE


def test_ties_and_immediate_budget_stop():
    strong, weak = np.tile([[1., -1., 1., -1.], [1., 1., -1., -1.]], 64)
    x = np.zeros((256, 64))
    x[:, :3] = strong[:, None]
    x[:, 3:5] = (weak - strong/2)[:, None]
    y = strong + weak/2
    cols, counts = check(x, y)
    assert counts == (1, 1, 1, 1, 1)
    # Only index 3 can win the exact tie between the two outsider columns.
    assert 3 in cols and 4 not in cols
    x[:, 3:5] = 0.
    cols, counts = check(x, strong)
    np.testing.assert_array_equal(cols, [0, 1, 2])
    assert counts[0] == 1 and counts[2] == 0
