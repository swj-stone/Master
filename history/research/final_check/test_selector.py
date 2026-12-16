"""Checks that use explicit moments, exact small occupancy laws and ridge refits."""

from itertools import product

import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import moments
from research.final_check.audit import occupancy, refit
from research.final_check.selector import chosen
from research.residual_peer.test_selector import redundant


def test_enumeration():
    s = np.array([0.5, 0.3, 0.2] + [0.0] * 30)
    k, pi, _, u, _ = occupancy(s, 0.0, 50)
    exact = sum(len(set(a)) * np.prod(pi[list(a)]) for a in product(range(3), repeat=5))
    assert u == pytest.approx(exact)
    assert k == np.ceil(exact)


@pytest.mark.parametrize("p", [33, 383, 384, 385, 5000])
def test_width_and_mass(p):
    rng = np.random.default_rng(p)
    for spread in (0.0, 0.1, 0.4, 1.0, 4.0):
        s = np.exp(rng.normal(size=p) * spread)
        k, pi, d, u, lo = occupancy(s, 1.0, 384)
        assert k / p < 0.821 and k + 1e-9 >= lo
        assert k <= np.ceil(d + 1e-8) or p < 384
        assert pi[np.argsort(-s)[:k]].sum() >= min(1, k / u) * (1 - 2 / (3 * np.e))


@pytest.mark.parametrize("p", [1, 32, 33, 500])
def test_no_information(p):
    x = np.zeros((90, p))
    y = np.arange(90.0)
    assert len(chosen(x, y, task="regression")[0]) == p
    x[:, 0] = y
    assert chosen(x, y, task="regression")[0].tolist() == [0]
    assert len(chosen(x, np.ones_like(y), task="regression")[0]) == p


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("seed", [7, 1129, 491])
def test_residual_and_shift(task, seed):
    x, y = redundant(task)
    m = 384
    z, _, _, s, b = moments(x, y, task, seed)
    k = occupancy(s, b, m)[0]
    base, expected, budget = refit(y, task, seed, z.T * np.sqrt(m + np.sqrt(m)), s, k)
    for f in (x, sparse.csr_matrix(x), x + 2**20):
        cols, meta = chosen(f, y, task=task, seed=seed)
        np.testing.assert_array_equal(cols, expected)
        assert meta["width"] == k and meta["budget"] == budget
        assert len(np.setdiff1d(cols, base)) == meta["exchanged"]


def test_duplicate_ties():
    y = np.arange(90.0)
    x = np.repeat(y[:, None], 40, axis=1)
    cols, info = chosen(x, y, task="regression")
    assert len(cols) == 32
    assert cols.tolist() == list(range(32))
    assert info["exchanged"] == 0


def test_sparse_equal_prevalence_cutoff():
    # Indicator columns of exactly the same prevalence in a single class have
    # tied gains when the peer rows are also disjoint.
    x = np.zeros((220, 100))
    x[np.arange(100), np.arange(100)] = 1.0
    y = np.arange(220) < 110
    seed = 1129
    z, _, _, rank, b = moments(x, y, "classification", seed)
    k = occupancy(rank, b, len(y))[0]
    scaled = z.T * np.sqrt(len(y) + np.sqrt(len(y)))
    _, reference, _ = refit(y, "classification", seed, scaled, rank, k)
    assert k == 78
    for array in (x, sparse.csr_matrix(x)):
        cols, _ = chosen(array, y, task="classification", seed=seed)
        np.testing.assert_array_equal(cols, reference)
