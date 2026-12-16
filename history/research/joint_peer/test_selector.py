"""Verify V8 fallbacks, prediction increments, integer search and pruning."""
import numpy as np
import pytest
from scipy import sparse

from research.crossfit_peer.selector import select_v8
from research.joint_peer.selector import optimize, select_v14
from research.joint_peer.verify import reference, subset_scores
from research.press_peer.calibrate import designs


@pytest.mark.parametrize("q", range(1, 9))
def test_bound(q):
    rng = np.random.default_rng(170+q)
    for rep in range(120):
        a = rng.integers(-5, 6, size=(q,q)) if rep<60 else rng.normal(size=(q,q))
        b = a + a.T
        expected = int(np.argmax(subset_scores(b)))
        assert optimize(b, False) == (expected, 0)
        mask, pruned = optimize(b)
        assert mask == expected and 0 <= pruned < 1<<q
    assert optimize(-np.eye(q)) == (0, (1<<q)-1)


def test_joint_and_ties():
    assert optimize([[3, -6], [-6, 3]])[0] == 1
    assert optimize([[-2, 6], [6, -2]])[0] == 3
    assert optimize(np.zeros((8,8)))[0] == 0
    for a in ([], [[np.inf]], np.eye(9), [[1, 2], [0, 1]]):
        with pytest.raises(ValueError):
            optimize(a)


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("csr", [True, False])
@pytest.mark.parametrize("n", [448, 768, 1300])
def test_direct_fit(task, csr, n):
    _, _, data, target = next(t for t in designs(88692, 512) if t[0]=="hidden" and t[1]==task)
    x = sparse.csr_matrix(data[:n]) if csr else data[:n]
    y = target[:n].copy()
    trace = {}
    opts = dict(task=task, seed=1129)
    chosen, info = select_v14(x, y, trace=trace, **opts)
    assert info["proposed"] > 0 and info["n_validation"] == min(384,n-384)
    np.testing.assert_array_equal(trace["base"], select_v8(x, y, **opts)[0])
    assert not np.intersect1d(trace["rows"], trace["validation"]).size
    assert not np.intersect1d(trace["removed"], trace["context"]).size
    expected = reference(x, y, task, trace)
    np.testing.assert_allclose(subset_scores(trace["matrix"]), expected, atol=2.e-9)
    assert abs(expected.max()-expected[trace["mask"]]) < 2.e-9
    np.testing.assert_array_equal(chosen, select_v14(x, y, prune=False, **opts)[0])
    indices = np.flatnonzero(trace["mask"] & (1 << np.arange(info["proposed"])))
    np.testing.assert_array_equal(np.setdiff1d(chosen, trace["base"]), np.sort(trace["incoming"][indices]))
    assert len(chosen)==len(trace["base"]) and len(indices)==info["accepted"]


@pytest.mark.parametrize("n,p", [(25,7), (400,500), (416,100), (447,128), (984,32)])
def test_fallback(n,p):
    rng = np.random.default_rng(541)
    x, y = rng.normal(size=(n,p)), rng.normal(size=n)
    cols, info = select_v14(x, y, task="regression")
    np.testing.assert_array_equal(cols, select_v8(x, y, task="regression")[0])
    assert info["expanded"] == info["proposed"] == info["pruned"] == 0
