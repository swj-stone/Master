"""Check fused votes against complete V3 and the contrast ranking against ridge refits."""
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import hadamard

from research.bounded_peer.selector import select_unpruned
from research.fused_peer.selector import select_contrast, select_v4


def check(x, y, task, seed=1129):
    expected, _ = select_unpruned(x, y, task=task, seed=seed)
    fused, details = select_v4(x, y, task=task, seed=seed)
    contrast, extra = select_contrast(x, y, task=task, seed=seed)
    np.testing.assert_array_equal(fused, expected)
    assert details["width"] == len(expected) == len(contrast) == extra["width"]
    assert 0 <= contrast[0] <= contrast[-1] < x.shape[1] and np.all(np.diff(contrast) > 0)
    return fused, contrast


def refits(x, y, task):
    """Small unsampled designs with nonconstant columns and distinct scores."""
    n, p = x.shape
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    target = np.eye(3)[y] if task == "classification" else (y / y.std())[:, None]
    target -= target.mean(axis=0)
    energy = np.sum(target**2)
    penalty = np.sqrt(n)

    def loss(*cols):
        a = np.vstack((z[:, cols], np.sqrt(penalty) * np.eye(len(cols))))
        b = np.pad(target, ((0, len(cols)), (0, 0)))
        return np.linalg.lstsq(a, b, rcond=None)[1].sum()

    peers = np.arange(p)
    noise = 0.
    if p > 32:
        peers = np.random.default_rng([1129, 963221]).choice(p, 8, replace=False)
        noise = n * energy / ((n - 1) * (n + penalty))
    single = np.array([loss(j) for j in range(p)])
    g = energy - single
    d = np.array([np.mean([single[k] - loss(k, j) for k in peers if j != k]) for j in range(p)])
    base = np.minimum(g, d)
    contrast = base + np.maximum(d-g, 0)**2 / d
    w = base**2 / (base + noise)
    k = int(np.ceil(w.sum()**2 / (w @ w)))
    return [np.sort(np.argsort(-r, kind="stable")[:k]) for r in (base, contrast)]


@pytest.mark.parametrize("p,task,seed", [(32, "regression", 7), (33, "regression", 1),
                                        (32, "classification", 10), (33, "classification", 7)])
def test_suppressor_exchange(p, task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(72, p))
    x[:, :12] += 2 * rng.normal(size=(72, 1))
    score = x[:, 0] - x[:, 1] + .5*x[:, 12] + rng.normal(size=72)
    y = np.digitize(score, [-.4, .8]) if task == "classification" else score
    expected = refits(x, y, task)
    assert not np.array_equal(*expected)
    assert {0, 1}.issubset(expected[1])
    np.testing.assert_array_equal(check(x, y, task), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_strides_and_sparse_sampling(dtype, task):
    rng = np.random.default_rng(76)
    x = rng.normal(size=(810, 514)).astype(dtype)
    x[np.abs(x) < 1.25] = 0
    x = x[::-1, ::-2]
    y = rng.normal(size=len(x)) if task == "regression" else rng.integers(0, 4, len(x))
    for data in (x, np.asfortranarray(x), sparse.csr_matrix(x)):
        check(data, y, task, seed=4)


def test_large_offsets_in_panel_and_candidates():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(192, 64))
    x[np.abs(x) < .8] = 0
    peers = np.random.default_rng([1129, 963221]).choice(x.shape[1], 8, replace=False)
    shifted = np.union1d(peers[:3], np.arange(6))
    y = x[:, shifted].sum(axis=1) + rng.normal(size=len(x))
    x[:, shifted] += 7.e6
    expected = refits(x, y, "regression")
    for data in (x, sparse.csr_matrix(x)):
        np.testing.assert_array_equal(check(data, y, "regression"), expected)


@pytest.mark.parametrize("values", [[-1, 0, 254], [0, 256, 8192], [-1.5, .2, .3], ["a", "b", "c"]])
def test_label_order_and_fallback(values):
    rng = np.random.default_rng(135)
    x = rng.normal(size=(420, 65))
    ids = rng.integers(0, 3, size=len(x))
    labels = np.asarray(values)[ids]
    saved = labels.copy()
    expected = check(x, ids, "classification")
    np.testing.assert_array_equal(check(x, labels, "classification"), expected)
    np.testing.assert_array_equal(labels, saved)


@pytest.mark.parametrize("p", [32, 33, 1024])
def test_ties_constants_and_zero_gain(p):
    a, b = hadamard(64)[1:3].astype(float)
    x = np.zeros((len(a), p))
    x[:, :3] = np.column_stack((a, b, b))
    x[:, -1] = 5.
    for data in (x, sparse.csr_matrix(x)):
        np.testing.assert_array_equal(check(data, 6*a + b, "regression"), [[0, 1], [0, 1]])
        check(data, np.ones(len(a)), "regression")


@pytest.mark.parametrize("p", [1, 32, 33])
def test_zero_class_energy(p):
    x = np.random.default_rng(42).normal(size=(7680, p))
    y = np.zeros(len(x), dtype=int)
    y[1] = 1  # Seed 1129 misses the rare class at both row budgets.
    for data, labels in [(x, y), (np.repeat(x[:48], 2, axis=0), np.tile([0, 1], 48))]:
        for cols in check(data, labels, "classification"):
            np.testing.assert_array_equal(cols, np.arange(p))
