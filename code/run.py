"""Generate independent fold records. Only score_locked() may ask for test scores."""

# ruff: noqa: E402
import os

for option in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[option] = "1"

import argparse
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from fronts import completion, front, hv
from game import (
    check_witnesses,
    decision,
    edge_masks,
    evaluate_game,
    exact_edges,
    paths,
    recommendations,
)
from panels import DATASETS, ROOT, load_data, prepare
from utility import Utility

DEFAULT = 0.95
QUOTAS = (0.85, 0.90, DEFAULT, 0.99)
PERMUTATIONS = 4
REPEATS = 3
SETTINGS = {"exact": (8, "ridge"), "tree": (8, "tree"), "search": (100, "ridge")}
OUT = ROOT / "analysis" / "runs"


def write_record(path, obj):
    content = json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    stage = path.with_suffix(".partial")
    stage.write_text(content + "\n", encoding="utf-8")
    stage.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_plan(discovery, gate, n, eps):
    if n != 8:
        raise ValueError("this analysis requires exactly eight groups")
    scores = {m: discovery(m) for m in range(1 << n)}
    edges = exact_edges(n)
    full_hv = hv(scores, n)
    losses = {}

    def loss(kept):
        if kept not in losses:
            restricted = {m: u for m, u in scores.items() if m & ~kept == 0}
            losses[kept] = full_hv - hv(restricted, n)
            if losses[kept] < -1e-12:
                raise ArithmeticError(
                    "a restricted exhaustive search cannot improve hypervolume"
                )
        return losses[kept]

    records = []
    for alpha in QUOTAS:
        game = evaluate_game(scores, edges, alpha, exact=True)
        policies = []
        for method, candidate in recommendations(game, exact=True, seed=0):
            if alpha != DEFAULT and method != "minpi":
                continue
            row = decision(method, candidate, n, eps, gate)
            row.update(raw_loss=loss(candidate), loss=loss(row["kept"]))
            policies.append(row)
        check_witnesses(game, gate)
        records.append(dict(game=game, decisions=policies))
    return dict(records=records, scores=scores, full_hv=full_hv)


def search_plan(discovery, gate, n, eps, seed):
    full = (1 << n) - 1
    budget = 8 * n + 2
    endpoints = {m: discovery(m) for m in [0, full]}
    leave = {
        **endpoints,
        **{full ^ (1 << i): discovery(full ^ (1 << i)) for i in range(n)},
    }
    candidate = sum(1 << i for i in range(n) if leave[full ^ (1 << i)] < leave[full])
    leave[candidate] = discovery(candidate)
    loo = decision("loo_auto", candidate, n, eps, gate)
    records = []
    for r in range(REPEATS):
        key = seed + 10 * r
        edges = paths(n, PERMUTATIONS, key)
        prefix = {m: discovery(m) for m in edge_masks(edges)}
        game = evaluate_game(prefix, edges, DEFAULT, exact=False)
        proposals = list(recommendations(game, exact=False, seed=key + 1))
        # Every path-based strategy pays for exactly the same initial masks.
        for _, mask in proposals:
            prefix[mask] = discovery(mask)
        decisions = [decision(method, m, n, eps, gate) for method, m in proposals]
        runs = [
            ("plain", endpoints, full),
            ("paths", prefix, full),
            ("loo_auto", leave, loo["kept"]),
        ]
        runs.extend((row["method"], prefix, row["kept"]) for row in decisions)
        searches = []
        for method, start, allowed in runs:
            trace = completion(start, allowed, n, budget, discovery, key + 2)
            frozen = front(trace, n)
            searches.append(
                dict(
                    method=method,
                    allowed=allowed,
                    initial=len(start),
                    queries=len(trace),
                    masks=list(trace),
                    front=frozen,
                    discovery_hv=hv(trace, n),
                )
            )
        check_witnesses(game, gate)
        records.append(
            dict(
                seed=key,
                game=game,
                decisions=decisions + [loo.copy()],
                searches=searches,
            )
        )
    return dict(records=records, budget=budget, draws=PERMUTATIONS)


def score_locked(plan, test):
    """Test receives retained masks and immutable discovery fronts, never a pool to rank."""
    n = plan["n"]
    base = test((1 << n) - 1)
    rows = []
    for rec in plan["records"]:
        policies, fronts = [], []
        for d in rec["decisions"]:
            delta = test(d["kept"]) - base
            policies.append(dict(**d, delta=delta, breach=delta < -plan["epsilon"]))
        for run in rec.get("searches", []):
            scores = {m: test(m) for m in run["front"]}
            fronts.append(
                dict(method=run["method"], test_hv=hv(scores, n), scores=scores)
            )
        rows.append(dict(alpha=rec["game"]["alpha"], policies=policies, fronts=fronts))
    return dict(full_test=base, records=rows)


def run_job(job):
    name, modes, folds_to_run, output = job
    start = perf_counter()
    data = load_data(name)
    task = {"abalone": "regression", "isolet": "multiclass"}.get(name, "binary")
    eps = 0.01 if task == "regression" else 0.005
    base = output / name
    base.mkdir(parents=True, exist_ok=True)
    # Store the five-way assignment as one byte per original row.
    assignment = data[2].astype("uint8").tobytes()
    for f in folds_to_run:
        for mode in modes:
            cap, learner = SETTINGS[mode]
            folder = base / f"{mode}-{f}"
            folder.mkdir(exist_ok=True)
            (folder / "folds.bin").write_bytes(assignment)
            begin = perf_counter()
            parts, groups, labels = prepare(name, *data, f, cap)
            n = len(groups)
            model = Utility(parts, groups, task, learner)
            seed = 731000 + 1000 * DATASETS.index(name) + 100 * f
            metadata = dict(
                dataset=name,
                fold=f,
                mode=mode,
                learner=learner,
                task=task,
                labels=labels,
                groups=groups,
                n=n,
                epsilon=eps,
                counts={k: len(v[1]) for k, v in parts.items()},
                folds_sha256=hashlib.sha256(assignment).hexdigest(),
                python=platform.python_version(),
                numpy=np.__version__,
                sklearn=sklearn.__version__,
            )
            logs = {"discovery": {}, "gate": {}}

            def query(role, mask):
                if mask not in logs[role]:
                    logs[role][mask] = float(model.score(role, mask))
                return logs[role][mask]

            args = partial(query, "discovery"), partial(query, "gate"), n, eps
            ready = perf_counter()
            trial = search_plan(*args, seed) if mode == "search" else exact_plan(*args)
            frozen = perf_counter()
            plan = dict(**metadata, **trial, log=logs)
            digest = write_record(folder / "plan.json", plan)
            outcome = score_locked(plan, lambda m: float(model.score("test", m)))
            write_record(folder / "outcomes.json", dict(plan_sha256=digest, **outcome))
            write_record(
                folder / "timing.json",
                dict(
                    prepare_s=ready - begin,
                    selection_s=frozen - ready,
                    export_and_test_s=perf_counter() - frozen,
                ),
            )
            print(
                name,
                f,
                mode,
                "complete",
                round(perf_counter() - start, 1),
                "s",
                flush=True,
            )
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--modes", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=range(5), default=list(range(5))
    )
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument(
        "--by-dataset",
        action="store_true",
        help="Load Fraud only once on low-memory machines",
    )
    parser.add_argument("--output", type=Path, default=OUT)
    opts = parser.parse_args()
    # Tree refits on Fraud dominate runtime. Separate folds may safely run
    # concurrently because their masks, learners and output files are local.
    folds = list(dict.fromkeys(opts.folds))
    jobs = []
    for d in dict.fromkeys(opts.datasets):
        heavy = d == "credit_card_fraud" and "tree" in opts.modes
        blocks = [[f] for f in folds] if heavy and not opts.by_dataset else [folds]
        for block in blocks:
            jobs.append((d, opts.modes, block, opts.output.resolve()))
    jobs.sort(key=lambda job: job[0] != "credit_card_fraud")
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        print("Finished:", *pool.map(run_job, jobs))


if __name__ == "__main__":
    main()
