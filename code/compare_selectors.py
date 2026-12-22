"""Fit-only filters, budgeted forward selection, original and proposed MinPI.
Run from Icomp. Plans and outcomes are written separately, never mixed into v1.
"""

# ruff: noqa: E402
import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from time import perf_counter

from anchor import METHODS, anchor_seeds, forward, nested
from bench_data import DATASETS, load_data, prepare, task_of
from fronts import completion, front, hv
from game import decision, edge_masks, evaluate_game, paths, recommendations
from panels import ROOT
from rankers import rankings
from run import write_record
from utility import Utility


def original(n, query, gate, seed, eps):
    full = (1 << n) - 1
    edges = paths(n, 4, seed)
    prefix = {m: query(m) for m in edge_masks(edges)}
    if prefix[full] <= 0:
        raise ValueError(
            "MinPI relative quota requires positive full discovery utility"
        )
    game = evaluate_game(prefix, edges, 0.95, False)
    proposals = list(recommendations(game, False, seed + 1))
    for _, m in proposals:
        prefix[m] = query(m)
    row = decision(*proposals[0], n, eps, gate)
    return prefix, row["kept"]


def design(n, query, gate, orders, seed, eps):
    budget = 8 * n + 2
    full = (1 << n) - 1
    starts = {name: nested(order, query) for name, order in orders.items()}
    branches, diagnostic = anchor_seeds(n, query)
    starts.update(branches)
    starts["plain"] = {0: query(0), full: query(full)}
    records = []
    for r in range(3):
        key = seed + 10 * r
        starts["minpi"], allowed = original(n, query, gate, key, eps)
        starts["sfs"] = forward(n, query, budget, key + 2)
        trials = []
        for name in METHODS:
            initial = starts[name]
            space = allowed if name == "minpi" else full
            trace = completion(initial, space, n, budget, query, key + 2)
            if len(trace) != budget:
                raise ArithmeticError((name, "incomplete budget", len(trace), budget))
            trials.append(
                dict(
                    method=name,
                    initial=len(initial),
                    masks=list(trace),
                    front=front(trace, n),
                    discovery_hv=hv(trace, n),
                    initial_front=front(initial, n),
                )
            )
        records.append(dict(seed=key, searches=trials))
    return dict(n=n, budget=budget, rankings=orders, anchor=diagnostic, records=records)


def final_scores(plan, test):
    rows = []
    for r in plan["records"]:
        fronts = []
        for trial in r["searches"]:
            first = {m: test(m) for m in trial["initial_front"]}
            last = {m: test(m) for m in trial["front"]}
            fronts.append(
                dict(
                    method=trial["method"],
                    scores=last,
                    test_hv=hv(last, plan["n"]),
                    initial_scores=first,
                    initial_hv=hv(first, plan["n"]),
                )
            )
        rows.append(dict(seed=r["seed"], fronts=fronts))
    return rows


def worker(args):
    name, folds, output = args
    task = task_of(name)
    eps = 0.01 if task == "regression" else 0.005
    raw = load_data(name)
    digest = hashlib.sha256(raw[2].astype("uint8").tobytes()).hexdigest()
    for f in folds:
        t0 = perf_counter()
        folder = output / name / str(f)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "folds.bin").write_bytes(raw[2].astype("uint8").tobytes())
        parts, groups, labels = prepare(name, *raw, f, 100)
        x, y, _ = parts["fit"]
        orders = rankings(x, y, groups, task, 731)
        model = Utility(
            {k: v for k, v in parts.items() if k != "test"}, groups, task, "ridge"
        )
        t1 = perf_counter()
        logs = {"discovery": {}, "gate": {}}

        def query(role, m):
            if m not in logs[role]:
                logs[role][m] = float(model.score(role, m))
            return logs[role][m]

        seed = 731000 + 1000 * DATASETS.index(name) + 100 * f
        details = design(
            len(groups),
            lambda m: query("discovery", m),
            lambda m: query("gate", m),
            orders,
            seed,
            eps,
        )
        plan = dict(
            dataset=name,
            fold=f,
            labels=labels,
            task=task,
            folds_sha256=digest,
            **logs,
            **details,
        )
        frozen = write_record(folder / "plan.json", plan)
        t2 = perf_counter()
        model.parts["test"] = parts["test"]
        outcomes = final_scores(plan, lambda m: model.score("test", m))
        write_record(
            folder / "outcomes.json", dict(plan_sha256=frozen, records=outcomes)
        )
        t3 = perf_counter()
        write_record(
            folder / "timing.json",
            dict(
                prepare_and_rank_s=t1 - t0,
                search_s=t2 - t1,
                test_s=t3 - t2,
                queries=len(logs["discovery"]),
            ),
        )
        print(
            name, f, len(groups), len(logs["discovery"]), round(t3 - t0, 2), flush=True
        )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    a.add_argument("--folds", type=int, choices=range(5), nargs="+", default=range(5))
    a.add_argument("--output", type=Path, default=ROOT / "analysis" / "comparison")
    args = a.parse_args()
    jobs = []
    folds = list(dict.fromkeys(args.folds))
    for name in dict.fromkeys(args.datasets):
        blocks = (
            [[f] for f in folds] if name in ("isolet", "credit_card_fraud") else [folds]
        )
        jobs.extend((name, block, args.output.resolve()) for block in blocks)
    jobs.sort(key=lambda j: (j[0] not in ("credit_card_fraud", "isolet"), j[1][0]))
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(worker, jobs))
    print("Complete in", round(perf_counter() - start, 2), "s")


if __name__ == "__main__":
    main()
