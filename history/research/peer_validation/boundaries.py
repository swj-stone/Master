"""Reproduce column-padding, duplicate and training-score boundary checks."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from research.fast_single.selector import select_fast
from research.peer_validation.stable import select_stable


def support(matrix, target, task="regression", seed=4):
    results = {}
    for label, selector in (("sampled", select_fast), ("representative", select_stable)):
        columns, info = selector(matrix, target, task=task, seed=seed)
        results[label] = {"width": len(columns), "columns": columns.tolist()}
        if label == "representative":
            results[label]["distinct_nonconstant"] = info["distinct_nonconstant"]
    return results


def dense_score_bound():
    """Check the analytic reverse-triangle bound directly against exact ridge gains."""
    rng = np.random.default_rng(787)
    z = rng.normal(size=(48, 12))
    z -= z.mean(axis=0)
    z /= z.std(axis=0)
    y = rng.normal(size=(48, 3))
    y -= y.mean(axis=0)
    a = z.T @ z + np.sqrt(len(z)) * np.eye(z.shape[1])
    d = np.diag(a)
    rho = a / np.sqrt(np.outer(d, d))
    u = (z.T @ y) / np.sqrt(d)[:, None]
    g = (u**2).sum(axis=1)
    lower, score = [], []
    for j in range(len(g)):
        k = np.arange(len(g)) != j
        r = rho[j, k]
        assert np.all((0 < np.abs(r)) & (np.abs(r) < 1))
        gain = ((u[j] - r[:, None] * u[k])**2).sum(axis=1) / (1 - r**2)
        bound = (np.sqrt(g[j]) - np.abs(r) * np.sqrt(g[k]))**2 / (1 - r**2)
        assert np.all(bound <= gain + 1e-12)
        lower.append(min(g[j], bound.mean()))
        score.append(min(g[j], gain.mean()))
    assert np.all(np.array(lower) > 0)
    assert np.all(np.array(lower) <= np.array(score) + 1e-12)
    return {"n": len(z), "p": z.shape[1], "outputs": y.shape[1], "seed": 787,
            "nonzero_peer_products_per_candidate": z.shape[1] - 1,
            "count_bound": 0.0, "min_new_bound_over_score": float(min(np.array(lower) / score)),
            "max_new_bound_over_score": float(max(np.array(lower) / score))}


def run():
    design = np.array([[-1., -1., 1.], [-1., 1., -1.],
                       [1., -1., -1.], [1., 1., 1.]])
    target = design @ np.array([7., 4., 4.])
    padding = {}
    for p in (32, 33):
        x = np.pad(design, ((0, 0), (0, p - 3)))
        padding[str(p)] = support(x, target)
        assert padding[str(p)] == support(sparse.csr_matrix(x), target)
        assert padding[str(p)]["representative"]["columns"] == [0, 1, 2]
    assert padding["32"]["sampled"]["columns"] == [0, 1, 2]
    assert padding["33"]["sampled"]["columns"] == [0, 1]

    z = design[:, 0]
    copies = np.tile(z[:, None], (1, 100))
    repeated = support(copies, z)
    assert repeated == support(sparse.csr_matrix(copies), z)
    assert repeated["sampled"]["width"] == 100
    assert repeated["representative"]["columns"] == [0]

    # The perturbation is in a row omitted by the eight-row signature.
    first = np.tile(z, 25)
    near = first.copy()
    near[1] = np.nextafter(near[1], np.inf)
    close = np.column_stack((first, first, near))
    near_result = support(close, first)
    assert near_result == support(sparse.csr_matrix(close), first)
    assert near_result["representative"]["distinct_nonconstant"] == 2

    # The middle sparse row differs; counts and endpoints match exactly.
    rows = np.array([1, 18, 94, 1, 18, 94, 1, 19, 94])
    cols = np.repeat([0, 1, 2], 3)
    x = sparse.csr_matrix((np.ones(9), (rows, cols)), shape=(100, 3))
    sparse_result = support(x, np.arange(100.))
    assert sparse_result == support(x.toarray(), np.arange(100.))
    assert sparse_result["representative"]["distinct_nonconstant"] == 2

    # Check that a wide panel containing genuine signals stays unchanged after
    # appending copies and constants, in both tasks and both storage formats.
    rng = np.random.default_rng(19)
    x = rng.normal(size=(780, 50))
    expanded = np.column_stack((x, x[:, [2, 11]], np.ones(len(x))))
    y = x[:, 0] + 0.4*x[:, 1]
    for task, response in (("regression", y), ("classification", y > 0)):
        for convert in (np.asarray, sparse.csr_matrix):
            original, meta = select_stable(convert(x), response, task=task, seed=19)
            padded, after = select_stable(convert(expanded), response, task=task, seed=19)
            np.testing.assert_array_equal(padded, original)
            np.testing.assert_array_equal(after["peers"], meta["peers"])
            np.testing.assert_array_equal(after["rank"][:50], meta["rank"])
    zeros = support(copies, np.ones(len(z)))
    assert zeros["representative"]["width"] == zeros["sampled"]["width"] == 100
    constant = support(np.ones_like(copies), z)
    assert constant["representative"]["width"] == 100

    # Large, constant output arrays carry no extra information in the receipt.
    return {"column_indexing": "zero-based", "base_matrix_rows": design.tolist(),
            "response_coefficients": [7, 4, 4], "seed": 4, "padding": padding,
            "copies_of_one_signal": {name: item["width"] for name, item in repeated.items()},
            "one_ulp_perturbation": near_result, "sparse_interior_difference": sparse_result,
            "all_zero_scores_retained_width": zeros["representative"]["width"],
            "all_constant_features_retained_width": constant["representative"]["width"],
            "wide_insertions": "same ranks, peers and support in dense/CSR classification/regression",
            "dense_score_bound": dense_score_bound()}


if __name__ == "__main__":
    result = run()
    path = Path(__file__).with_name("boundaries.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(path)
