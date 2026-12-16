import numpy as np
import pytest
from scipy import sparse

from research.crossfit_peer.selector import select_v8
from research.joint_peer.selector import select_v14
from research.press_peer.calibrate import designs
from research.triage_peer.selector import select_v15
from research.triage_peer.verify import exhaustive


@pytest.mark.parametrize("kind", ["hidden", "group", "ordinary"])
@pytest.mark.parametrize("task", ["classification","regression"])
@pytest.mark.parametrize("csr", [True,False])
def test_unpruned_reference(kind, task, csr):
    seed = 884321
    _, _, data, target = next(t for t in designs(seed,128) if t[:2]==(kind,task))
    x = sparse.csr_matrix(data[:768]) if csr else data[:768]
    y = target[:768]
    kw = dict(task=task, seed=seed)
    v8 = select_v8(x, y, **kw)[0]
    v14 = select_v14(x, y, **kw)[0]
    np.testing.assert_array_equal(select_v15(x, y, **kw, fixed=True, gate=False)[0], v14)
    for opt in ({}, {"fixed":True}, {"ridge":2}, {"price":0.}, {"price":1., "ridge":3}):
        trace = {}
        cols, info = select_v15(x, y, trace=trace, **kw, **opt)
        assert trace
        np.testing.assert_array_equal(trace["base"], v8)
        value, ref, rid, mask, count = exhaustive(x, y, task, trace)
        assert count >= trace["profile_count"]
        assert trace["risk"]-trace["credit"] == pytest.approx(value, abs=1.e-10)
        np.testing.assert_array_equal(ref,cols)
        assert rid == info["lambda_id"] and mask == trace["mask"]
        assert info["deleted"] == len(v8)-len(cols) <= len(v8)//4
        assert info["accepted"] == len(np.setdiff1d(cols,v8))
        assert np.all(np.isin(trace["context"],cols))
        if trace["matrix"] is not None:
            assert not np.intersect1d(trace["rows"], trace["validation"]).size
        if opt.get("fixed"):
            assert len(v8)==len(cols)


@pytest.mark.parametrize("n,p", [(30, 12),(400,256),(420,90),(447,50),(900,32)])
def test_v8_fallback(n,p):
    rng = np.random.default_rng(119)
    x, y = rng.normal(size=(n,p)), rng.normal(size=n)
    cols, info = select_v15(x,y,task="regression")
    np.testing.assert_array_equal(cols,select_v8(x,y,task="regression")[0])
    assert not (info["deleted"] or info["accepted"] or info["lambda_id"])


def test_gate_and_repeatability():
    rng = np.random.default_rng(153)
    x = rng.normal(size=(810,512))
    y = x[:,:8].sum(axis=1)+rng.normal(size=len(x))
    opts = dict(task="regression",seed=883)
    a, info = select_v15(x,y,**opts)
    b, other = select_v15(x,y,**opts)
    np.testing.assert_array_equal(a,b)
    assert info == other and info["screened"] and not info["expanded"]
    assert select_v15(x,y,gate=False,**opts)[1]["expanded"]


def test_no_signal_and_bad_options():
    x, y = np.ones((768,75)), np.zeros(768)
    actual = select_v15(x,y,task="regression")[0]
    np.testing.assert_array_equal(actual,select_v8(x,y,task="regression")[0])
    for kw in (dict(price=np.nan), dict(ridge=4), dict(price=-1)):
        with pytest.raises(ValueError):
            select_v15(x,y,task="regression",**kw)


def test_rounding_at_deletion_boundary():
    # A pair of adjacent votes observed in real_sim. Reassociation changes
    # whether the two weights tie. Only one deletion fits the mass budget.
    import ctypes as ct
    from research.triage_peer import selector

    p, k, n, energy = 40, 20, 50000, 163.47916666666666
    scores = np.zeros(p)
    scores[:8], scores[8:k-2] = 2., 1.1
    scores[k-2:k] = [.9154776158402111, .9154776158402113]
    ids = np.arange(3*p, dtype=np.int64)
    core = np.arange(8, dtype=np.int64)
    trace = dict(rows=np.arange(384), base=ids[:k].copy(), scores=scores[:k],
                 p=p, n=n, c=1, context=core, energy=energy, price=.25, fixed=False,
                 norm=1., ridge=0)
    stats = (ct.c_int * (selector.ELIGIBLE+1))()
    stats[selector.NCONTEXT] = len(core)
    chosen = selector.prepare().decide(ids.ctypes.data, p, k, n, 1, energy, scores.ctypes.data,
                                       core.ctypes.data, stats, None, 1., .25, 0, 0, None)
    value, ref, *_ = exhaustive(None, None, "classification", trace)
    alt, other, *_ = exhaustive(None, None, "classification", trace, reassociate=True)
    assert chosen == k-1 and value == pytest.approx(alt, abs=1.e-14)
    np.testing.assert_array_equal(ids[:chosen], ref)
    assert ref[-1] == k-1 and other[-1] == k-2
