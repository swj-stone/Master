"""Check selective peer evaluation against ridge refits and the complete panel."""
import numpy as np
import pytest
from scipy import sparse

from research.selective_peer.selector import _undecided, select_marginal, select_unpruned, select_v2


def refit_support(x, y, task):
    """Small unsampled designs: compute each gain from a penalized least-squares fit."""
    n, p = x.shape
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    target = np.eye(3)[y] if task == "classification" else (y / y.std())[:, None]
    target -= target.mean(axis=0)
    penalty = np.sqrt(n)

    def loss(*columns):
        design = z[:, columns]
        gram = design.T @ design + penalty * np.eye(len(columns))
        coef = np.linalg.solve(gram, design.T @ target)
        return np.sum((target - design @ coef)**2) + penalty * np.sum(coef**2)

    single = np.array([loss(j) for j in range(p)])
    gains = np.sum(target**2) - single
    peers = np.arange(p)
    weights = gains
    if p > 32:
        peers = np.random.default_rng([1129, 963221]).choice(p, 8, replace=False)
        reference = n * np.sum(target**2) / ((n - 1) * (n + penalty))
        weights = gains**2 / (gains + reference)
    width = int(np.ceil(weights.sum()**2 / (weights @ weights)))
    conditional = [np.mean([single[k] - loss(k, j) for k in peers if k != j])
                   for j in range(p)]
    scores = np.minimum(gains, conditional)
    return np.sort(np.argsort(-scores)[:width]), np.sort(np.argsort(-gains)[:width])


@pytest.mark.parametrize("p,task,seed", [(32, "classification", 1), (32, "regression", 2),
                                        (33, "classification", 1), (33, "regression", 3)])
def test_peer_ranking_with_marginal_width(p, task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(72, p))
    x[:, 1:8] += .85 * x[:, :1]
    raw = x[:, 0] + .7 * x[:, 8] + 1.2 * rng.normal(size=len(x))
    y = np.digitize(raw, [-.4, .8]) if task == "classification" else raw
    peer, marginal = refit_support(x, y, task)
    assert not np.array_equal(peer, marginal)  # each example requires an actual exchange
    for selector in (select_v2, select_unpruned):
        cols, info = selector(x, y, task=task)
        np.testing.assert_array_equal(cols, peer)
        assert info["width"] == len(peer)
    np.testing.assert_array_equal(select_marginal(x, y, task=task)[0], marginal)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pruning_on_sampled_rows_and_noncontiguous_csr(task):
    rng = np.random.default_rng(32)
    x = rng.normal(size=(1001, 256)).astype(np.float32)
    x[np.abs(x) < 1.25] = 0
    y = rng.integers(0, 4, len(x)) if task == "classification" else rng.normal(size=len(x))
    csr = sparse.csr_matrix(x)
    for name in ("data", "indices", "indptr"):
        array = getattr(csr, name)
        storage = np.empty(2 * len(array), dtype=array.dtype)
        storage[::2] = array
        setattr(csr, name, storage[::2])
    for data in (x, csr):
        cols, info = select_v2(data, y, task=task, seed=4)
        complete, _ = select_unpruned(data, y, task=task, seed=4)
        marginal, _ = select_marginal(data, y, task=task, seed=4)
        np.testing.assert_array_equal(cols, complete)
        assert len(cols) == len(marginal)
        assert 0 <= info["evaluated"] < x.shape[1]


@pytest.mark.parametrize("p", [32, 33])
def test_ties_and_zero_scores(p):
    a = np.tile([-1., 1., -1., 1.], 16)
    b = np.tile([-1., -1., 1., 1.], 16)
    x = np.zeros((len(a), p))
    x[:, :3] = np.column_stack((a, b, b))
    for selector in (select_v2, select_unpruned, select_marginal):
        np.testing.assert_array_equal(selector(x, 6*a + b, task="regression")[0], [0, 1])
        np.testing.assert_array_equal(selector(x, np.ones_like(a), task="regression")[0],
                                      np.arange(p))
    fixed, _ = select_marginal(x, np.ones_like(a), task="regression", width=2)
    np.testing.assert_array_equal(fixed, [0, 1])


@pytest.mark.parametrize("p", [32, 33])
def test_missing_sampled_class_cannot_amplify_roundoff(p):
    x = np.random.default_rng(42).normal(size=(7680, p))
    y = np.zeros(len(x), dtype=int)
    y[1] = 1  # seed 1129 misses row 1 at both row budgets
    for selector in (select_v2, select_unpruned, select_marginal):
        cols, info = selector(x, y, task="classification", seed=1129)
        np.testing.assert_array_equal(cols, np.arange(p))
        assert info["positive"] == 0


@pytest.mark.parametrize("p", [32, 33])
def test_identical_class_distributions_have_zero_gain(p):
    # Every feature vector occurs exactly once with each label.
    x = np.repeat(np.random.default_rng(43).normal(size=(48, p)), 2, axis=0)
    y = np.tile([0, 1], 48)
    for selector in (select_v2, select_unpruned, select_marginal):
        cols, info = selector(x, y, task="classification")
        np.testing.assert_array_equal(cols, np.arange(p))
        assert info["positive"] == 0


def test_rounded_width_cannot_admit_a_zero_score_column():
    # V1's effective width could round 3 up to 3.0000000000000004 before ceil.
    x = np.zeros((4, 33))
    x[:, :3] = np.array([-1., 1., -1., 1.])[:, None]
    for selector in (select_v2, select_unpruned, select_marginal):
        cols, _ = selector(x, np.array([0., 0., 0., 1.]), task="regression", seed=4)
        np.testing.assert_array_equal(cols, [0, 1, 2])


def test_sparse_cancellation_near_variance_threshold():
    x = np.random.default_rng(8).normal(size=(384, 64))
    x[:, :8] += 7e6
    y = x[:, :8].sum(axis=1)
    expected, marginal = refit_support(x, y, "regression")
    for data in (x, sparse.csr_matrix(x)):
        for selector in (select_v2, select_unpruned):
            np.testing.assert_array_equal(selector(data, y, task="regression")[0], expected)
        np.testing.assert_array_equal(select_marginal(data, y, task="regression")[0], marginal)


def test_inverted_screen_matches_explicit_bounds_at_ties_and_extreme_widths():
    # The optimized path inverts a sorted envelope rather than building p x h bounds.
    rng = np.random.default_rng(136)
    gain = rng.integers(0, 35, 127).astype(float)
    peers = rng.choice(len(gain), 8, replace=False).astype(np.int64)
    lower = np.maximum(gain[:, None] - gain[peers], 0.).mean(axis=1)
    guard = 1.e-9 * gain.max()
    order = np.sort(gain)[::-1]
    for k in (1, 2, 32, 63, 126):
        inside = np.maximum(order[k-1] - gain[peers], 0.).mean()
        expected = np.flatnonzero((gain >= inside-guard) & (lower <= order[k]+guard))
        np.testing.assert_array_equal(_undecided(gain, peers, k), expected)
