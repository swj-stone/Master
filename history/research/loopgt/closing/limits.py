"""Concrete limitations of the group projection at a fixed proposal. No selector changes."""

from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.group_peer.selector import _choose, _gains
from research.group_peer.verify import direct

A = np.arange(384, dtype=np.int64)
C = A + 384
U = np.tile([-1.0, -1.0, 1.0, 1.0], 192)
V = np.tile([-1.0, 1.0, -1.0, 1.0], 192)


def evaluate(X, y, w):
    ids = np.arange(X.shape[1], dtype=np.int64)
    native = _gains(X, y, "regression", dict(p=len(ids), rows=A), C, ids, 1, w)
    reference = direct(X, y, "regression", A, C, ids, 1, w)
    return {
        "native": None if native is None else native.tolist(),
        "direct": None if reference is None else reference.tolist(),
        "illustrative_drop": _choose(len(ids) - 1, w, native, (0.0, 0.01)),
    }


def example(m):
    # Exact coordinates in the orthogonal basis u,v,uv, all of equal length.
    alpha, beta = Q(5 * m * m + 2, m), Q(-6 * m * m - 3)
    slopes = [
        alpha,
        (m * alpha + beta) / (m * m + 1),
        (2 * m * alpha + beta) / (4 * m * m + 1),
        Q(0),
    ]
    assert slopes == [alpha, -1, 1, 0]
    assert slopes[1] + slopes[2] == 0 and m * slopes[1] + 2 * m * slopes[2] == m
    loss = beta**2 / (alpha**2 + beta**2)
    X = np.column_stack([U, m * U + V, 2 * m * U + V, U * V])
    y = float(alpha) * U + float(beta) * V
    details = evaluate(X, y, 1)

    def residual(k):
        fitted = np.linalg.lstsq(X[A, :k], y[A], rcond=None)[0]
        return float(np.sum((X[C, :k] @ fitted - y[C]) ** 2) / np.sum(y[C] ** 2))

    measured = residual(1) - residual(4)
    np.testing.assert_allclose(measured, float(loss), rtol=1e-12)
    assert sum(details["native"][1:]) < 1e-15
    return {
        "m": m,
        "alpha": str(alpha),
        "beta": str(beta),
        "slopes": list(map(str, slopes)),
        "exact_proxy_loss": "0",
        "exact_original_ols_loss": str(loss),
        "observed_original_ols_loss": measured,
        **details,
    }


def check_panel():
    from research.group_peer.benchmark import registry
    from research.group_peer.selector import select_v16

    active, constant = 0, []
    for case, i, _ in registry.inputs(set(range(426))):
        trace = {}
        _, info = select_v16(
            case.selection_X(), case.y, task=case.task, seed=case.seed, trace=trace
        )
        if info["checked"]:
            active += 1
            values = np.asarray(case.y)[trace["group_rows"]]
            if np.all(values == values[0]):
                constant.append(i)
    assert active == 130
    return dict(active=active, constant_check_response=constant)


def main():
    X = np.column_stack([U, U + 1e-7 * V])
    tests = {}
    for name, value in (
        ("near_dependent", None),
        ("constant_zero", 0.0),
        ("constant_point_one", 0.1),
    ):
        target = U + V
        if value is not None:
            target[C] = value
        tests[name] = evaluate(X, target, 0)
    with threadpool_limits(1):
        result = dict(
            scope="Fixed proposal and kernel tests. No claim about upstream admission.",
            family=[example(m) for m in (1, 10, 100)],
            limits=tests,
            panel=check_panel(),
        )
    path = Path(__file__).with_name("evidence") / "limits.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["limits"], result["panel"])


if __name__ == "__main__":
    main()
