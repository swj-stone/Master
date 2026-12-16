import numpy as np
import pytest
from scipy import sparse

from research.group_peer.selector import _choose, _gains, select_v16
from research.group_peer.verify import direct
from research.triage_peer.selector import select_v15


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("kind", ["csr", "dense", "strided", "large_offset"])
@pytest.mark.parametrize("w", [0, 4])
def test_group_least_squares(task, kind, w):
    rng = np.random.default_rng(8993)
    x = rng.normal(size=(801, 48))
    x[rng.random(x.shape)<.8] = 0.
    x[:,12] = 0.
    y = x[:,2]+x[:,22]-x[:,28]+rng.normal(size=len(x))
    if task == "classification":
        y = np.digitize(y, [-.9, 0., .7]).astype(str)
    if kind == "large_offset":
        x[:, 3] += 1.e11
        x[:, 4] = 1.e13
    if kind in ("csr", "large_offset"):
        x = sparse.csr_matrix(x)
    elif kind == "strided":
        x = x[:,::-1].astype(np.float32, order="F")
    rows, extra = np.arange(384), np.arange(400, 743)
    ids = np.arange(30, dtype=np.int64)
    t = dict(p=x.shape[1], rows=rows)
    actual = _gains(x, y, task, t, extra, ids, 20, w)
    expected = direct(x, y, task, rows, extra, ids, 20, w)
    np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_paired_selection(task):
    active = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(1700, 128))
        y = x[:,:60].sum(axis=1)+rng.normal(size=len(x))
        if task == "classification":
            y = y > 0.
        kw = dict(task=task, seed=seed)
        t = {}
        chosen, info = select_v16(x, y, trace=t, overhead=0, **kw)
        reference, first = select_v15(x, y, **kw)
        assert np.isin(reference, chosen).all()
        assert len(chosen)+info["deleted"] == len(reference)+first["deleted"]
        assert first["deleted"] == info["offered"]
        np.testing.assert_array_equal(chosen, np.unique(chosen))
        np.testing.assert_array_equal(chosen, select_v16(x, y, overhead=0, **kw)[0])
        if not info["checked"]:
            continue
        active += 1
        assert not np.intersect1d(t["group_rows"],t["rows"]).size
        assert not np.intersect1d(t["group_rows"],t.get("validation", [])).size
        assert len(t["group_rows"]) == info["n_group"]
        d = first["deleted"]
        assert info["deleted"] in (0,d//2,d)
        restored = select_v16(x, y, price=0, **kw)[0]
        np.testing.assert_array_equal(restored, np.sort(t["ids"]))
        np.testing.assert_allclose(t["gain"], direct(x, y, task, t["rows"], t["group_rows"],
                                                    t["ids"], len(reference), d//2), atol=1.e-10)
    assert active


def test_conservative_ties_and_undefined_response():
    assert _choose(4,2,None,(1.,2.)) == 0
    assert _choose(4,2,[0.,1.,1.],(1.,2.)) == 0
    assert _choose(4,2,[0.,1.,0.],(1.,2.)) == 2
    assert _choose(4,2,[0.,0.,0.],(1.,2.)) == 4
    x = np.ones((500,40))
    y = np.ones(500)
    assert _gains(x,y,"regression",dict(p=40,rows=np.arange(384)),
                  np.arange(384,500),np.arange(10),8,1) is None
    with pytest.raises(ValueError):
        select_v16(x,y,task="regression",price=np.nan)


def test_group_information_beyond_core():
    rng = np.random.default_rng(101)
    x = rng.normal(size=(768,30))
    y = x[:,0]+x[:,15:20].sum(axis=1)
    check = np.arange(384,768)
    ids = np.arange(20,dtype=np.int64)
    t = dict(p=30,rows=np.arange(384))
    gain = _gains(x,y,"regression",t,check,ids,10,5)
    assert gain[2] > .6
    x[:,10:20] = x[:,:10]
    assert _gains(x,y,"regression",t,check,ids,10,0)[1] < 1.e-12


@pytest.mark.parametrize("task", ["regression","classification"])
def test_tall_ridge_matches_direct_fit(task):
    from research.group_peer.wide_test import LARGE_N, large_scores

    rng = np.random.default_rng(1635)
    x = rng.normal(size=(LARGE_N+128, 8))
    y = x[:,3]+rng.normal(size=len(x))
    if task == "classification":
        y = np.where(y>0., 1., -1.)
    ids = np.array([1,3,4])
    result = large_scores(x,y,{"sample":ids},task)["score_sample"]
    z = x[:,ids]
    z = (z-z[:LARGE_N].mean(axis=0))/z[:LARGE_N].std(axis=0)
    a = np.vstack((z[:LARGE_N],LARGE_N**.25*np.eye(len(ids))))
    mean = y[:LARGE_N].mean()
    v = np.r_[y[:LARGE_N]-mean, np.zeros(len(ids))]
    pred = z[LARGE_N:] @ np.linalg.lstsq(a,v,rcond=None)[0]+mean
    truth = y[LARGE_N:]
    if task == "classification":
        expected = np.mean([(np.sign(pred[truth==q])==q).mean() for q in (-1,1)])
    else:
        expected = 1.-np.sum((truth-pred)**2)/np.sum((truth-truth.mean())**2)
    assert result == pytest.approx(expected,abs=1.e-12)
