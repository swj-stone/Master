import numpy as np
import pytest
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.linear_model import Ridge
from utility import Utility, auc


def test_ties():
    for k in (1, 4, 18):
        y = np.arange(20) < k
        v = np.arange(20) % 3
        assert auc(y, v) == pytest.approx(roc_auc_score(y, v))
        assert auc(y, np.ones(20)) == 0.5


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_refit_equivalence_and_roles(task):
    rng = np.random.default_rng(42)
    x = rng.normal(loc=2, size=(100, 4))
    x[:, 2] = x[:, 1]
    y = (
        rng.normal(size=100)
        if task == "regression"
        else np.arange(100) % (2 if task == "binary" else 3)
    )
    parts = {"fit": (x[:60], y[:60], None), "discovery": (x[60:], y[60:], None)}
    groups = [[0], [1, 2], [3]]
    oracle = Utility(parts, groups, task, "ridge")
    z = (y[:, None] == np.arange(3)) if task == "multiclass" else y
    for mask in range(8):
        cols = [j for i, g in enumerate(groups) if mask & (1 << i) for j in g]
        pred = (
            Ridge(alpha=1).fit(x[:60, cols], z[:60]).predict(x[60:, cols])
            if cols
            else np.broadcast_to(z[:60].mean(axis=0), z[60:].shape)
        )
        ref = (r2_score if task == "regression" else roc_auc_score)(z[60:], pred)
        assert oracle.score("discovery", mask) == pytest.approx(ref, abs=1e-12)
    assert all(k == "discovery" for k, m in oracle.cache)


def test_cache_is_role_specific():
    x = np.arange(100)[:, None]
    y = x[:, 0] > 50
    parts = {"fit": (x, y, None), "gate": (x, y, None), "test": (x, ~y, None)}
    for model in ("ridge", "tree"):
        oracle = Utility(parts, [[0]], "binary", model)
        assert oracle.score("gate", 1) == 1
        assert oracle.score("test", 1) == 0
