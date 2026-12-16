"""Independent ridge residual and redundancy checks for V6."""
import numpy as np
import pytest
from scipy import sparse

from research.adaptive_peer.diagnostic import moments
from research.fused_peer.selector import prepare, select_v4
from research.residual_peer.selector import select_unadjusted, select_v6


def reference(x, y, task, seed, adjusted=True):
    """Recompute votes in NumPy and refit the protected peers via augmented least squares."""
    base, info = select_v4(x, y, task=task, seed=seed)
    k, p = len(base), x.shape[1]
    default = base, (0, 0, 0)
    if p <= 32 or k < 3 or k == p:
        return default
    peers = np.random.default_rng([seed, 963221]).choice(p, 8, replace=False)
    kept = np.intersect1d(peers, base)
    budget = min(k // 2, p - k, k - len(kept))
    if not len(kept) or not budget:
        return default

    m = info["sketch_size"]
    rows = np.arange(m, dtype=np.int64)
    if len(y) > m:
        prepare().sample_rows(len(y), m, seed, rows.ctypes.data)
    target = y[rows]
    if task == "classification":
        labels, ids = np.unique(target, return_inverse=True)
        target = np.eye(len(labels))[ids]
    else:
        target = (target / target.std())[:, None]
    target = target - target.mean(axis=0)
    diag = m + np.sqrt(m)
    scaled, _, _, rank, _ = moments(x, y, task, seed)
    z = scaled.T * np.sqrt(diag)
    overlap = z[:, kept].T @ z[:, base] / m
    overlap[kept[:, None] == base] = 0.
    if np.max(np.sum(overlap**2, axis=1)) <= max(1., (k-1)/4):
        return default

    candidates = np.setdiff1d(base, kept)
    priority = candidates[np.argsort(-rank[candidates], kind="stable")]
    fixed = np.union1d(kept, priority[:k - len(kept) - budget])
    design = np.vstack((z[:, kept], m**.25 * np.eye(len(kept))))
    rhs = np.pad(target, ((0, len(kept)), (0, 0)))
    residual = target - z[:, kept] @ np.linalg.lstsq(design, rhs, rcond=None)[0]
    value = np.sum((z.T @ residual)**2, axis=1) / diag
    factor = 2 * np.log1p(p - k) if adjusted else 1.
    value[base] += factor * m * np.sum(residual**2) / ((m-1) * diag)
    value[fixed] = -np.inf
    support = np.union1d(fixed, np.argsort(-value, kind="stable")[:budget])
    return support, (1, budget, len(np.setdiff1d(support, base)))


def redundant(task, n=563):
    rng = np.random.default_rng(653)
    shared, secondary, noise = rng.standard_normal((3, n))
    x = rng.standard_normal((n, 96))
    x[:, :32] = shared[:, None] + .1 * x[:, :32]
    x[:, 32:40] += secondary[:, None]
    x[np.abs(x) < .55] = 0.
    x[:, -1] = 0.
    y = shared + .38 * secondary + .35 * noise
    if task == "classification":
        y = np.digitize(y, [-.4, .8]) * 300
    return x, y


def check(x, y, task, seed):
    expected, counters = reference(x, y, task, seed)
    buffers = (x.data, x.indices, x.indptr, y) if sparse.issparse(x) else (x, y)
    original = [a.copy() for a in buffers]
    for _ in range(2):
        cols, info = select_v6(x, y, task=task, seed=seed)
        np.testing.assert_array_equal(cols, expected)
        assert tuple(info[name] for name in ("activated", "budget", "exchanged")) == counters
    for a, b in zip(buffers, original):
        np.testing.assert_array_equal(a, b)
    return counters


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("n,seed", [(202, 1129), (563, 2027)])
def test_residual_refit_on_redundant_data(task, n, seed):
    x, y = redundant(task, n)
    for data in (np.asfortranarray(x), sparse.csr_matrix(x)):
        active, budget, changed = check(data, y, task, seed)
        assert active and 0 < budget
        # The shorter multiclass sketch passes the redundancy gate but
        # the search penalty blocks every proposed change.
        if task == "classification" and n == 202:
            assert changed == 0
        else:
            assert 0 < changed <= budget


@pytest.mark.parametrize("p", [1, 32, 33, 96])
def test_no_target_signal(p):
    x = np.random.default_rng(357).normal(size=(209, p))
    assert check(x, np.ones(len(x)), "regression", 1129) == (0, 0, 0)


def test_narrow_and_independent_columns_bypass():
    x, y = redundant("regression")
    assert check(x[:, :32], y, "regression", 1129) == (0, 0, 0)
    x = np.random.default_rng(79).normal(size=(384, 96))
    assert check(x[:, ::-1], x[:, :40].sum(axis=1), "regression", 2027) == (0, 0, 0)


def test_sparse_large_offsets():
    x, y = redundant("regression")
    x[:, :32] += 2.e9
    assert check(sparse.csr_matrix(x), y, "regression", 1129)[2] > 0


def test_budget_limited_by_number_of_outsiders():
    x, y = redundant("regression")
    assert check(x[:, :35], y, "regression", 1129) == (1, 1, 0)
    assert check(x[:, :36], y, "regression", 1129)[:2] == (1, 2)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_multiplicity_penalty_does_not_increase_exchanges(task):
    x, y = redundant(task)
    for seed in (1129, 2027, 3469):
        cols, info = select_unadjusted(x, y, task=task, seed=seed)
        expected, counters = reference(x, y, task, seed, adjusted=False)
        np.testing.assert_array_equal(cols, expected)
        assert info["exchanged"] == counters[-1]
        assert check(x, y, task, seed)[-1] <= counters[-1]


def test_single_active_column():
    x = np.zeros((384, 96))
    x[:, 13] = np.arange(len(x))
    assert check(x, x[:, 13], "regression", 1129) == (0, 0, 0)


def audit_activated(folder):
    """Recompute both residual rules outside the timer for every activated case."""
    from threadpoolctl import threadpool_limits
    from research.residual_peer.benchmark import panels, registry
    from research.residual_peer.report import load_arms

    arms = load_arms(folder / "paired.csv")
    ids = set(arms["v6"].index[arms["v6"].activated.eq(1)])
    seen = set()
    with threadpool_limits(1):
        for case, i, _ in registry.inputs(ids):
            x = case.selection_X()
            for name in ("v6", "unadjusted"):
                row = arms[name].loc[i]
                cols, counters = reference(x, case.y, case.task, case.seed, name == "v6")
                if (panels.bench.digest(cols) != row.cols_sha or
                        counters != (row.activated, row.budget, row.exchanged)):
                    raise ValueError(f"Independent residual check failed at {i}, {name}")
            seen.add(i)
    if seen != ids:
        raise ValueError("Incomplete activation coverage")
    print(f"Verified both residual rules on {len(seen)} activated configurations.")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=audit_activated.__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    audit_activated(parser.parse_args().evidence)
