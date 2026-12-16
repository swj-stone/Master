"""Check the adaptive peer width, including the contributions of discarded columns."""
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import hadamard

from research.bounded_peer.selector import select_unpruned, select_v3


def check_paths(x, y, task, expected=None, seed=1129):
    full, _ = select_unpruned(x, y, task=task, seed=seed)
    cols, info = select_v3(x, y, task=task, seed=seed)
    np.testing.assert_array_equal(cols, full)
    if expected is not None:
        np.testing.assert_array_equal(cols, expected)
    assert info["width"] == len(full)
    assert 1 <= info["k_lo"] <= len(full) <= info["k_hi"] <= x.shape[1]
    if x.shape[1] > 32:
        assert info["evaluated"] + info["skipped"] == x.shape[1]
        assert info["positive"] + info["zero"] == x.shape[1]
    return info


def refit_support(x, y, task):
    """Independent oracle for small, unsampled designs via augmented least squares."""
    n, p = x.shape
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    response = np.eye(3)[y] if task == "classification" else (y / y.std())[:, None]
    response -= response.mean(axis=0)
    energy = np.sum(response**2)
    penalty = np.sqrt(n)

    def loss(*cols):
        design = np.vstack((z[:, cols], np.sqrt(penalty) * np.eye(len(cols))))
        target = np.pad(response, ((0, len(cols)), (0, 0)))
        return np.linalg.lstsq(design, target, rcond=None)[1].sum()

    peers = np.arange(p)
    reference = 0.
    if p > 32:
        peers = np.random.default_rng([1129, 963221]).choice(p, 8, replace=False)
        reference = n * energy / ((n - 1) * (n + penalty))
    single = np.array([loss(j) for j in range(p)])
    conditional = [np.mean([single[k] - loss(k, j) for k in peers if j != k])
                   for j in range(p)]
    scores = np.minimum(energy - single, conditional)
    weights = scores**2 / (scores + reference)
    k = int(np.ceil(weights.sum()**2 / (weights @ weights)))
    return np.sort(np.argsort(-scores, kind="stable")[:k])


# In all four examples, using marginal gains for K changes its value. Ranking
# by marginal gain at the correct K would also change the selected columns.
@pytest.mark.parametrize("p,task,seed", [(32, "classification", 24), (32, "regression", 27),
                                        (33, "classification", 11), (33, "regression", 16)])
def test_peer_width_and_ranking_match_refits(p, task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(72, p))
    x[:, 1:8] += .85 * x[:, :1]
    raw = x[:, 0] + .7 * x[:, 8] + 1.2 * rng.normal(size=len(x))
    y = np.digitize(raw, [-.4, .8]) if task == "classification" else raw
    check_paths(x, y, task, refit_support(x, y, task))


def test_certifies_width_despite_many_nonzero_tail_columns():
    z = hadamard(64).astype(float)
    tail = z[:, np.resize(np.arange(4, 64), 4093)] + 1.e-4 * z[:, 1:2]
    x = np.column_stack((z[:, 1:4], tail))
    y = z[:, 1] + .7 * z[:, 2] + .3 * z[:, 3]
    info = check_paths(x, y, "regression", [0, 1])
    assert info["zero"] == 0 and info["skipped"] > 0 and info["resolved"]


def test_tiny_positive_tail_can_change_ceiling():
    # Effective width 2.00000000104. Truncating tiny weights would return 2.
    z = hadamard(64).astype(float)
    # Keep the peers nonconstant, so that the width bound must be checked.
    x = z[:, np.resize(np.arange(4, 64), 4096)]
    x[:, :3] = z[:, 1:4]
    check_paths(x, z[:, 1] + z[:, 2] + .002 * z[:, 3], "regression", [0, 1, 2])


def test_constant_peers_require_no_conditional_products():
    z = hadamard(64).astype(float)
    x = np.zeros((64, 4096))
    x[:, :3] = z[:, 1:4]  # Seed 1129 draws eight peers outside these columns.
    info = check_paths(sparse.csr_matrix(x), z[:, 1] + .5*z[:, 2], "regression", [0, 1])
    assert info["evaluated"] == 0


@pytest.mark.parametrize("p", [32, 33])
def test_cutoff_tie_and_null_target(p):
    a, b = hadamard(64)[1:3].astype(float)
    x = np.zeros((len(a), p))
    x[:, :3] = np.column_stack((a, b, b))
    check_paths(x, 6*a + b, "regression", [0, 1])
    check_paths(x, np.ones(len(a)), "regression", np.arange(p))


@pytest.mark.parametrize("p", [32, 33])
def test_zero_class_signal(p):
    x = np.random.default_rng(42).normal(size=(7680, p))
    y = np.zeros(len(x), dtype=int)
    y[1] = 1  # The sampled rows miss the only minority label.
    info = check_paths(x, y, "classification", np.arange(p))
    assert info["positive"] == 0
    # Both labels are sampled, but every row occurs once with each label.
    check_paths(np.repeat(x[:48], 2, axis=0), np.tile([0, 1], 48), "classification", np.arange(p))


def test_rounding_cannot_add_zero_score_column():
    x = np.zeros((4, 33))
    x[:, :3] = np.array([-1., 1., -1., 1.])[:, None]
    check_paths(x, [0., 0., 0., 1.], "regression", [0, 1, 2], seed=4)


def test_offset_repair_preserves_sparse_and_dense_support():
    x = np.random.default_rng(8).normal(size=(384, 64))
    x[:, :8] += 7.e6
    y = x[:, :8].sum(axis=1)
    expected = refit_support(x, y, "regression")
    for data in (x, sparse.csr_matrix(x)):
        check_paths(data, y, "regression", expected)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_sampled_mixed_density_inputs(task):
    rng = np.random.default_rng(54)
    x = rng.normal(size=(513, 257)).astype(np.float32)
    x[np.abs(x) < 1.3] = 0
    y = rng.integers(0, 4, len(x)) if task == "classification" else rng.normal(size=len(x))
    for data in (x[:, ::-1], sparse.csr_matrix(x)):
        check_paths(data, y, task, seed=4)
