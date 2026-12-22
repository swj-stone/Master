"""Controlled XGBoost microbenchmark, independent of the archived campaign.

Run with ../venv/Scripts/python.exe -B code/benchmark.py from Icomp. The
standalone sampled_minima function also accepts other deterministic scorers.
"""

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from random import Random
from statistics import median
from time import perf_counter, process_time

import xgboost as xgb
from sklearn.metrics import roc_auc_score

from game import edge_masks, paths
from panels import ROOT, load_data, prepare


DATASETS = ("spambase", "madelon")
SEEDS = (731000, 731010, 731020)
METHODS = ("independent", "lazy", "paths")
ALPHA = 0.95
K = 4
ROUNDS = 100
PARAMS = dict(
    max_depth=4,
    eta=0.1,
    nthread=1,
    seed=731,
    tree_method="hist",
    objective="binary:logistic",
    device="cpu",
)


def independent(n, draws, seed):
    """One independent uniform size, then one uniform subset per feature/draw."""
    rng = Random(seed)
    edges = []
    for i in range(n):
        other = [1 << j for j in range(n) if j != i]
        edges.append([sum(rng.sample(other, rng.randrange(n))) for _ in range(draws)])
    return edges


def sampled_minima(edges, score, alpha=ALPHA, *, lazy=True, complete=False):
    """Memoize scores locally. Return the minimum and first -1 witness per bit.

    A losing predecessor has marginal 0 or +1. Once the running minimum is
    nonpositive we can skip the successor without changing that minimum, any
    future stopping decision, or the first negative witness. Full-edge statistics
    (e.g. mean marginals) require complete=True, which scores all distinct masks.
    """
    n = len(edges)
    full = (1 << n) - 1
    if not n or not 0 < alpha <= 1:
        raise ValueError("require nonempty features and 0 < alpha <= 1")
    cache = {}

    def lookup(mask):
        if mask not in cache:
            value = float(score(mask))
            if not isfinite(value):
                raise ValueError("non-finite utility")
            cache[mask] = value
        return cache[mask]

    quota = alpha * lookup(full)
    if quota <= 0:
        raise ValueError("nonpositive full utility")
    if complete:
        for mask in edge_masks(edges):
            lookup(mask)
    first, labels = {}, []
    skipped = 0
    for i, masks in enumerate(edges):
        if not masks or any(s < 0 or s > full or s & (1 << i) for s in masks):
            raise ValueError("need valid predecessors for each feature")
        best = 1
        for s in masks:
            before = lookup(s)
            if not complete and lazy and best <= 0 and before < quota:
                skipped += 1
                continue
            after = lookup(s | (1 << i))
            best = min(best, int(after >= quota) - int(before >= quota))
            if best == -1:
                first[str(i)] = dict(mask=s, before=before, after=after)
                break
        labels.append(best)
    return dict(
        quota=quota,
        labels=labels,
        witnesses=first,
        harmful=len(first),
        unique_masks=len(cache),
        fits=len(cache) - int(0 in cache),
        skipped=skipped,
    )


def measure(job):
    name, rotation = job
    seed = SEEDS[rotation]
    parts, groups, labels = prepare(name, *load_data(name), fold=0, cap=100)
    x, y, _ = parts["fit"]
    z, w, _ = parts["discovery"]
    n = len(groups)

    def score(mask):
        if not mask:
            return 0.5
        cols = [c for i, g in enumerate(groups) if mask & (1 << i) for c in g]
        train = xgb.DMatrix(x[:, cols], label=y, nthread=1)
        model = xgb.train(PARAMS, train, num_boost_round=ROUNDS)
        return roc_auc_score(w, model.inplace_predict(z[:, cols]))

    score((1 << n) - 1)  # one untimed warm-up, no cache passed to any method
    order = METHODS[rotation:] + METHODS[:rotation]
    runs = {}
    for method in order:
        start, cpu = perf_counter(), process_time()
        edges = (paths if method == "paths" else independent)(n, K, seed)
        stat = sampled_minima(
            edges, score, lazy=(method == "lazy"), complete=(method == "paths")
        )
        stat.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
        runs[method] = stat
        print(name, seed, method, stat["fits"], round(stat["wall_s"], 2), flush=True)
    for key in ("quota", "labels", "witnesses"):
        if runs["independent"][key] != runs["lazy"][key]:
            raise RuntimeError(f"lazy result changed: {name}, {seed}, {key}")
    if runs["lazy"]["fits"] > runs["independent"]["fits"]:
        raise RuntimeError("lazy fit count regression")
    if runs["paths"]["fits"] > 1 + K * (n - 1):
        raise RuntimeError("path fit count exceeded bound")
    return dict(dataset=name, seed=seed, order=order, features=labels, methods=runs)


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    jobs = [(d, r) for d in DATASETS for r in range(len(SEEDS))]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(measure, jobs))
    medians = {
        name: {
            method: {
                key: median(
                    rec["methods"][method][key]
                    for rec in results
                    if rec["dataset"] == name
                )
                for key in ("fits", "wall_s", "cpu_s", "harmful")
            }
            for method in METHODS
        }
        for name in DATASETS
    }
    report = dict(
        scope="Controlled CPU microbenchmark, not a replay of the archived hybrid campaign.",
        protocol="Fold 0, fit/discovery only, F cap 100, ROC AUC, empty AUC 0.5.",
        timing="Six concurrent one-thread workers. One warm-up fit per worker. Fresh cache per method. Includes schedule, fitting, scoring and minimum labels. Excludes data loading and preprocessing.",
        interpretation="Independent and lazy use identical edges. Paths couple features and score every node. Seed medians describe this machine under load.",
        alpha=ALPHA,
        draws=K,
        rounds=ROUNDS,
        params=PARAMS,
        xgboost=xgb.__version__,
        python=platform.python_version(),
        processor=platform.processor(),
        platform=platform.system(),
        workers=len(jobs),
        medians=medians,
        runs=results,
    )
    out = ROOT / "analysis" / "speed.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(medians, indent=2))


if __name__ == "__main__":
    main()
