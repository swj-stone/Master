"""Rank eight groups for the fixed six-group retention experiment.

Only the fit block and the archived discovery table enter the rankings.
All orders run from strongest to weakest, with lower raw group index first
on ties. Keep the first six groups for the common two-deletion comparison.
"""

# ruff: noqa: E402
import os

if __name__ == "__main__":
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"

import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
import rankers
from anchor import anchor_seeds


def _orders(x, y, groups, task, scores, timing, raw=None):
    n = len(groups)
    scores = {int(m): float(v) for m, v in scores.items()}
    if n != 8 or set(scores) != set(range(1 << n)):
        raise ValueError("expected eight groups with all 256 discovery scores")
    start = perf_counter_ns()
    orders = rankers.rankings(x, y, groups, task, seed=731, raw=raw, timing=timing)
    timing["all_four_rankers_ms"] = (perf_counter_ns() - start) / 1e6

    start = perf_counter_ns()
    current = 0
    path = []
    for _ in range(n):
        candidates = (i for i in range(n) if not current & (1 << i))
        best = max(candidates, key=lambda i: (scores[current | (1 << i)], -i))
        current |= 1 << best
        path.append(best)
    orders["sfs"] = path
    timing["sfs_ms"] = (perf_counter_ns() - start) / 1e6

    start = perf_counter_ns()
    _, record = anchor_seeds(n, scores.__getitem__)
    masks = record["anchors"]
    prefix = [(a ^ b).bit_length() - 1 for a, b in zip(masks, masks[1:])]
    for method, tail in record["orders"].items():
        orders[method] = prefix + tail
    timing["all_four_anchors_ms"] = (perf_counter_ns() - start) / 1e6
    if (
        prefix != path[:3]
        or len(orders) != 9
        or any(sorted(order) != list(range(n)) for order in orders.values())
    ):
        raise ValueError("invalid ordering or inconsistent greedy prefix")
    return orders


def extra_orders(x, y, groups, task, scores, *, raw=None):
    """Return nine full orders and optionally export the four fit-only scores."""
    return _orders(x, y, groups, task, scores, {}, raw=raw)


def main():
    from bench_data import DATASETS, load_data, task_of
    from run_index import panel

    base = Path(__file__).resolve().parents[1] / "analysis"
    dest = base / "all_metrics"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    times = []
    for dataset in DATASETS:
        data = load_data(dataset)
        digest = sha256(data[2].astype("uint8").tobytes()).hexdigest()
        for fold in range(5):
            source = base / "index" / dataset / str(fold) / "plan.json"
            plan = json.loads(source.read_text(encoding="utf-8"))
            parts, groups, labels = panel(dataset, data, fold)
            if (
                plan["dataset"],
                plan["fold"],
                plan["folds_sha256"],
                plan["groups"],
                plan["labels"],
            ) != (dataset, fold, digest, groups, labels):
                raise ValueError(f"fit-panel mismatch at {source}")
            x, y, _ = parts["fit"]
            timing = dict(dataset=dataset, fold=fold)
            scores = {int(m): v for m, v in plan["scores"].items()}
            orders = _orders(x, y, groups, task_of(dataset), scores, timing)
            rows.append(dict(dataset=dataset, fold=fold, labels=labels, orders=orders))
            times.append(timing)
        print(dataset, "complete", flush=True)
    if len(rows) != 50:
        raise ValueError("expected ten datasets and five folds")
    with (dest / "rank_times.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(times[0]))
        writer.writeheader()
        writer.writerows(times)
    (dest / "orders.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
