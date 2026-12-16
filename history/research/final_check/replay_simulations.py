"""Replay the six published methods on 64 simulations and three Iris splits.

Run python -m research.lowdim.build_native first, then
python -m research.final_check.replay_simulations from the bundle root.
Only the released table, panel generator and scikit-learn's bundled Iris are
needed as data sources. Exact byte comparisons depend on the numerical stack.
"""

from hashlib import sha256
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.feature_selection import f_classif, f_regression
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from research.final_check.selector import chosen
from research.selective_peer.selector import select_marginal

PAPER = Path(__file__).resolve().parents[2] / "paper/minpi-lowdim/final"
ARMS = ("peer", "automatic", "matched", "F_fixed", "random_fixed", "full")


def digest(array):
    return (
        ""
        if array is None
        else sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
    )


def iris_panel(seed):
    """Recreate research.final_check.independent.task_cases for bundled Iris."""
    x, y = load_iris(return_X_y=True)
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y
    )
    return x[train], y[train], x[test], y[test]


def f_support(x, y, task, k):
    """Single-block adaptation of conditional_dense.original_tasks.paper_splits.f_support."""
    block = x.astype(np.float64)
    block -= block.mean(axis=0)
    scorer = f_regression if task == "regression" else f_classif
    scores = np.nan_to_num(scorer(block, y)[0], nan=-np.inf)
    return np.sort(np.argsort(-scores, kind="stable")[:k])


def selections(x, y, task, seed):
    settings = dict(task=task, seed=seed)
    peer = chosen(x, y, **settings)[0]
    k = len(peer)
    yield "peer", peer
    yield "automatic", select_marginal(x, y, **settings)[0]
    yield "matched", select_marginal(x, y, width=k, **settings)[0]
    yield "F_fixed", f_support(x, y, task, k)
    yield (
        "random_fixed",
        np.sort(np.random.default_rng(seed).permutation(x.shape[1])[:k]),
    )
    yield "full", np.arange(x.shape[1])


def evaluate(x, y, xt, truth, cols, task, solver):
    """Reproduce feature_game_eval.panels.fit and experiments.minpi_study.train.

    Metrics follow experiments.stable_minpi_stress.metric for simulations and
    research.final_check.independent.evaluate for Iris.
    """
    if len(cols) != x.shape[1]:
        x, xt = x[:, cols], xt[:, cols]
    estimator = Ridge if task == "regression" else RidgeClassifier
    model = make_pipeline(
        StandardScaler(), estimator(alpha=1.0, solver=solver, max_iter=250, tol=0.001)
    ).fit(x, y)
    if task == "regression":
        pred = model.predict(xt)
        return pred, None, r2_score(truth, pred)
    decision = model.decision_function(xt)
    labels = (
        (decision > 0).astype(int) if decision.ndim == 1 else decision.argmax(axis=1)
    )
    pred = model.classes_[labels]
    return pred, decision, balanced_accuracy_score(truth, pred)


def replay(rows, panel):
    metadata = next(r for r in rows if r.arm == "peer")
    iris = metadata.dataset == "iris"
    x, y, xt, truth = iris_panel(metadata.seed) if iris else panel(metadata)
    task = "regression" if metadata.metric == "R2" else "classification"
    solver = "lsqr" if iris else "cholesky"
    inputs = dict(
        train_sha=digest(x),
        target_sha=digest(y),
        test_sha=digest(xt),
        truth_sha=digest(truth),
    )
    reference = {r.arm: r for r in rows}
    for arm, cols in selections(x, y, task, metadata.seed):
        row = reference[arm]
        pred, decision, score = evaluate(x, y, xt, truth, cols, task, solver)
        observed = dict(
            **inputs,
            n_train=len(y),
            n_test=len(truth),
            p=x.shape[1],
            metric="R2" if task == "regression" else "BA",
            k=len(cols),
            cols_sha=digest(cols),
            pred_sha=digest(pred),
            decision_sha=digest(decision),
            score=score,
        )
        mismatches = [
            key for key, value in observed.items() if getattr(row, key) != value
        ]
        if mismatches:
            raise ValueError((row.dataset, row.seed, arm, mismatches))


def main():
    panel = run_path(str(PAPER / "simulations.py"))["panel"]
    frame = pd.read_csv(
        PAPER / "results.csv", keep_default_na=False, float_precision="round_trip"
    )
    rows = frame[
        ((frame.study == "development") & frame.dataset.str.startswith("sim_"))
        | ((frame.study == "additional") & (frame.dataset == "iris"))
    ]
    cases = {
        (f"sim_{design}_{task}_p{p}", seed)
        for design in ("proxy", "diffuse")
        for task in ("classification", "regression")
        for p in (64, 256)
        for seed in range(64064, 64072)
    }
    cases.update(("iris", seed) for seed in (1129, 2027, 4099))
    keys = {(name, seed, arm) for name, seed in cases for arm in ARMS}
    if len(rows) != len(keys) or set(zip(rows.dataset, rows.seed, rows.arm)) != keys:
        raise ValueError(
            "Expected exactly six arms on each of 64 simulations and three Iris splits"
        )
    with threadpool_limits(limits=1):
        for _, group in rows.groupby(["dataset", "seed"]):
            replay(list(group.itertuples()), panel)
    print(f"Verified {len(rows)} rows across 64 simulations and 3 Iris splits.")
    print(
        "Inputs, widths, selected columns, predictions, decisions and scores match exactly."
    )
    print("No timings remeasured.")


if __name__ == "__main__":
    main()
