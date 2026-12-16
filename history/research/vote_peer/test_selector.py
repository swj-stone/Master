"""Native selector vs freshly fitted ridge models and unpruned peer checks."""
import numpy as np
import pytest
from scipy import sparse

from research.guarded_peer.stress import contrast
from research.substitute_peer.selector import select_v11
from research.substitute_peer.test_selector import tied_copies
from research.vote_peer.calibrate import GRID, designs
from research.vote_peer.replay import reference
from research.vote_peer.selector import DEFAULT_LIMIT, select_v12


def verify(x, y, task="regression", seed=1129, **kw):
    trace = {}
    expected, details = reference(x, y, task, seed, trace=trace, **kw)
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    before = [buf.copy() for buf in buffers]
    for _ in range(2):
        cols, info = select_v12(x, y, task=task, seed=seed, **kw)
        np.testing.assert_array_equal(cols, expected)
        for name, value in details.items():
            assert info[name] == value, name
        assert len(cols) == info["width"] == len(trace["base"])
        assert info["exchanged"] == len(np.setdiff1d(cols, trace["base"]))
        assert 0 <= info["blocked"] <= info["checked"] <= info["screened"]
        if info["adaptive"]:
            assert info["checked"] - info["blocked"] == info["exchanged"] == len(trace["log"])
            assert set(trace["fixed"]) <= set(cols)
            for step in trace["log"]:
                assert step["gain"] > step["fee"]
                assert step["cost"] <= step["noise"]
                assert step["reconstruction"] <= kw.get("limit", DEFAULT_LIMIT)
    for a, b in zip(buffers, before):
        np.testing.assert_array_equal(a, b)
    return cols, info


@pytest.mark.parametrize("csr", [False, True])
def test_exact_signed_copies(csr):
    x, y = tied_copies()
    x[:, [17, 19]] *= -1
    x[:, :16] += 2.e9
    x = sparse.csr_matrix(x) if csr else np.asfortranarray(x)
    cols, info = verify(x, y, penalty=0.)
    assert {0, 1, 16, 21} <= set(cols)
    assert set(range(17, 21)).isdisjoint(cols)
    assert info["blocked"] == 4 and info["exchanged"] == 2


@pytest.mark.parametrize("policy", GRID.values())
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_policy_reference(policy, task):
    seed = 883001
    _, _, x, y = next(t for t in designs(seed, 128) if t[0] == "noisy_group" and t[1] == task)
    _, info = verify(x[:768], y[:768], task, seed, policy=policy)
    assert info["attempted"]


@pytest.mark.parametrize("sign", ["opposing", "aligned"])
def test_both_deletion_paths(sign):
    seed = 879001
    _, task, x, y, _ = next(r for r in contrast(seed) if r[:2] == (sign, "regression"))
    _, info = verify(x[:768], y[:768], task, seed)
    assert info["replaced"]


def test_vetoes():
    x, y = tied_copies()
    _, info = verify(x, y, penalty=1e6)
    assert info["attempted"] and not info["replaced"]
    _, info = verify(x, y, limit=1e-5)
    assert info["replaced"] and not info["exchanged"]


def test_multiclass():
    x, y = tied_copies()
    verify(x, np.digitize(y, [-1.2, .2, 1.4]), "classification")


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_unchanged_routes(p):
    rng = np.random.default_rng(113)
    x = rng.normal(size=(513, p))
    for y in (np.ones(513), rng.normal(size=513)):
        cols, info = verify(x, y)
        assert not info["adaptive"]
        np.testing.assert_array_equal(cols, select_v11(x, y, task="regression")[0])


@pytest.mark.parametrize("kw", [dict(policy=-1), dict(policy=8), dict(policy=1.7), dict(limit=-1.),
                                dict(penalty=np.inf), dict(rho=np.nan)])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        select_v12(*tied_copies(), task="regression", **kw)
