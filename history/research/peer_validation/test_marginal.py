"""Check the independent comparator against the published gain and archived kernel."""
import numpy as np
import pytest
from scipy import sparse

from research.fast_single.selector import select_fast
from research.peer_validation.marginal import select_marginal


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("shape", [(1_021, 13), (1_021, 33), (62, 87)])
@pytest.mark.parametrize("as_sparse", [False, True])
def test_matched_scores_and_own_width(shape, task, as_sparse):
    n, p = shape
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, p)).astype(np.float32)
    x[rng.random(x.shape) > 0.18] = 0.
    x[:, -1] = x[:, 0]
    y = rng.normal(size=n) if task == "regression" else rng.integers(0, 4, size=n)
    x = sparse.csr_matrix(x) if as_sparse else x[:, ::-1]
    peer_cols, peer = select_fast(x, y, task=task, seed=527)
    expected = peer["tier_scores"][0]
    marginal_cols, marginal = select_marginal(x, y, task=task, seed=527, width=len(peer_cols))
    np.testing.assert_array_equal(marginal["rank"], expected)
    np.testing.assert_array_equal(marginal_cols, np.sort(np.argsort(-expected, kind="stable")[:len(peer_cols)]))
    cols, own = select_marginal(x, y, task=task, seed=527)
    np.testing.assert_array_equal(own["rank"], expected)
    weights = expected / expected.max()
    if p > 32:
        weights *= expected / (expected + peer["null_scale"])
    expected_k = min(p, int(np.ceil(weights.sum()**2 / (weights @ weights))))
    assert own["width"] == expected_k
    np.testing.assert_array_equal(cols, np.sort(np.argsort(-expected, kind="stable")[:expected_k]))


@pytest.mark.parametrize("p", [2, 35])
def test_ties_constants_and_cancellation(p):
    # Large common offsets exercise the shifted sparse fallback. The last column
    # is constant. A fixed budget must resolve the other exact ties by index.
    z = np.tile([-1., 1.], 15)
    x = np.tile((1.e11 + z)[:, None], (1, p))
    x[:, -1] = 1.e11
    for xdata in (x, sparse.csr_matrix(x)):
        cols, info = select_marginal(xdata, z, task="regression", width=1)
        np.testing.assert_array_equal(cols, [0])
        direct_gain = len(z)**2 / (len(z) + np.sqrt(len(z)))
        np.testing.assert_allclose(info["rank"][:-1], direct_gain)
        assert info["rank"][-1] == 0.
        full, _ = select_marginal(xdata, np.ones_like(z), task="regression")
        np.testing.assert_array_equal(full, np.arange(p))
        first, _ = select_marginal(xdata, np.ones_like(z), task="regression", width=1)
        np.testing.assert_array_equal(first, [0])


def test_fixed_width_checked_against_matrix():
    x = np.zeros((4, 4))
    for k in (0, 5):
        with pytest.raises(ValueError, match="Width"):
            select_marginal(x, np.arange(4), task="regression", width=k)
