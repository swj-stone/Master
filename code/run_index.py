"""Controlled deletion experiment. Run from Icomp with the shared Python."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
from time import perf_counter

# run sets the BLAS thread limits before importing numpy.
from run import ROOT, write_record
import numpy as np
from sklearn.feature_selection import f_classif, f_regression
from anchor import harmful_width
from availability import Archive
from bench_data import DATASETS, EXTRA, load_data, prepare, task_of
from fronts import front, hv
from game import evaluate_game, exact_edges
from utility import Utility

OUT = ROOT / "analysis" / "index"
N = 8
EPS = 1e-12
METHODS = (
    "random",
    "minpi",
    "neg_width",
    "min_delta",
    "shapley",
    "banzhaf",
    "loo",
    "order0",
    "order1",
    "bound",
    "joint",
)


def panel(name, data, fold):
    if name not in EXTRA:
        return prepare(name, *data, fold, N)
    parts, _, labels = prepare(name, *data, fold, 100)
    x, y, _ = parts["fit"]
    f = f_regression if name == "diabetes" else f_classif
    cols = np.sort(np.argsort(-f(x, y)[0], kind="stable")[:N])
    return (
        {k: (a[:, cols], b, ids) for k, (a, b, ids) in parts.items()},
        [[i] for i in range(N)],
        [labels[i] for i in cols],
    )


def plan_for(scores):
    edges = exact_edges(N)
    features = evaluate_game(scores, edges, 0.95, True)["features"]
    archive = Archive(scores, N)
    p, q = archive.profile(1)
    for i, row in enumerate(features):
        row.update(
            order0=p[i],
            order1=q[i],
            neg_width=-harmful_width(
                [(scores[s], scores[s | (1 << i)]) for s in edges[i]]
            ),
        )
    pairs = list(archive.pairs())
    for row in pairs:
        i, h, d = row["i"], row["h"], row["pair"]
        row["random"] = 0
        for m in METHODS[1:7]:
            row[m] = features[i][m] + features[h][m]
        row["front"] = front({s: v for s, v in scores.items() if not s & d}, N)
        if not row["lower"] - EPS <= row["joint"] <= row["bound"] + EPS:
            raise ArithmeticError("pair certificate violated")
    selected = {}
    for m in METHODS:
        best = min(r[m] for r in pairs)
        selected[m] = [r["pair"] for r in pairs if r[m] <= best + EPS]
    return dict(
        scores=scores,
        features=features,
        pairs=pairs,
        selected=selected,
        base=front(scores, N),
    )


def evaluate(plan, test):
    def realized(masks):
        return hv({s: test[s] for s in masks}, N)

    base = realized(plan["base"])
    ex = Archive(test, N)
    losses = {
        row["pair"]: dict(
            realized=base - realized(row["front"]),
            diagnostic=ex.loss(row["pair"]),
            discovery=row["joint"],
        )
        for row in plan["pairs"]
    }
    metrics = {}
    for method, tied in plan["selected"].items():
        metrics[method] = {
            field: fmean(losses[d][field] for d in tied)
            for field in ("realized", "diagnostic", "discovery")
        }
        metrics[method]["ties"] = len(tied)
    return dict(test=test, base_hv=base, losses=losses, metrics=metrics)


def run_task(name):
    data = load_data(name)
    split_hash = hashlib.sha256(data[2].astype("uint8").tobytes()).hexdigest()
    for f in range(5):
        dest = OUT / name / str(f)
        dest.mkdir(parents=True, exist_ok=True)
        parts, groups, labels = panel(name, data, f)
        assert len(groups) == N
        model = Utility(parts, groups, task_of(name), "ridge")
        scores = {s: model.score("discovery", s) for s in range(1 << N)}
        if name not in EXTRA:
            old = json.loads(
                (
                    ROOT / "analysis" / "runs" / name / f"exact-{f}" / "plan.json"
                ).read_text(encoding="utf-8")
            )
            assert old["folds_sha256"] == split_hash and old["labels"] == labels
            assert max(abs(old["scores"][str(s)] - u) for s, u in scores.items()) < EPS
        plan = dict(
            dataset=name,
            fold=f,
            labels=labels,
            groups=groups,
            folds_sha256=split_hash,
            **plan_for(scores),
        )
        digest = write_record(dest / "plan.json", plan)
        test = {s: model.score("test", s) for s in range(1 << N)}
        report = evaluate(plan, test)
        write_record(dest / "outcomes.json", dict(plan_sha256=digest, **report))
    return name


if __name__ == "__main__":
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name in pool.map(run_task, DATASETS):
            print("completed", name, flush=True)
    print(f"Wall time {perf_counter() - start:.2f}s")
