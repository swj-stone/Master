"""Audit the 50 comparison plans against their held-out outcomes and earlier runs.

The audit uses logged utility values and fit-only rankings as observations.
It does not refit models. Run from Icomp with python code/verify_extension.py.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
import math
from pathlib import Path
from random import Random

from verify import (
    ROOT,
    ROWS,
    edges,
    envelope,
    match,
    proposed,
    read_json,
    require,
    score_table,
)

DATASETS = (*ROWS, "breast_cancer", "wine", "diabetes", "digits")
FILTERS = ("f_score", "mi", "ridge_coef", "extra_trees")
VARIANTS = ("anchor", "no_penalty", "single_quota", "max_drop")
METHODS = ("plain", "minpi", *FILTERS, "sfs", *VARIANTS)


def union_measure(pairs):
    """Integrate the indicator on each elementary interval between endpoints."""
    points = sorted({v for edge in pairs for v in edge})
    return math.fsum(
        b - a
        for a, b in zip(points, points[1:])
        if any(after <= a < b <= before for before, after in pairs)
    )


def anchor_prefixes(d, n, record):
    """Recover greedy parents, all four orderings, then the four nested tails."""
    full = (1 << n) - 1
    prefix = [0, full]
    parents = []
    parent = 0
    for depth in range(4):
        parents.append(parent)
        layer = [parent + (1 << i) for i in range(n) if not (parent >> i) & 1]
        prefix.extend(layer)
        if depth < 3:
            parent = min(layer, key=lambda m: (-d[m], m))
    require(len(set(prefix)) == len(prefix) == 4 * n - 4, "anchor layer size")
    widths, keys = {}, {v: {} for v in VARIANTS}
    threshold = 0.95 * d[full]
    for i in range(n):
        bit = 1 << i
        if parent & bit:
            continue
        raw = [(d[s], d[s + bit]) for s in parents]
        clipped = [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in raw]
        widths[str(i)] = union_measure(clipped)
        # The production summation may differ from the elementary-interval
        # integral by one ulp. Check it before using its exact bits to break ties.
        w = record["widths"][str(i)]
        match(w, widths[str(i)], f"width[{i}]")
        gain = clipped[-1][1] - clipped[-1][0]
        penalties = dict(
            anchor=w,
            no_penalty=0.0,
            single_quota=float(any(a >= threshold > b for a, b in raw)),
            max_drop=max([0.0] + [a - b for a, b in clipped]),
        )
        for method in VARIANTS:
            keys[method][i] = (penalties[method] - gain, i)
    orders = {v: sorted(row, key=row.get) for v, row in keys.items()}
    match(
        record,
        dict(anchors=parents, orders=orders, initial=len(prefix), widths=widths),
        "anchor",
    )
    runs = {}
    for v, order in orders.items():
        chain = accumulate((1 << i for i in order), initial=parent)
        runs[v] = list(dict.fromkeys([*prefix, *chain]))
        require(len(runs[v]) == 5 * n - 9, "anchor tail size")
    return runs


def minpi_prefix(d, g, n, seed, epsilon):
    """Reconstruct the matched-count prefix from the sampled marginal edges."""
    full = (1 << n) - 1
    require(d[full] > 0, "nonpositive full utility")
    threshold = 0.95 * d[full]
    queried, features = set(), []
    for i, masks in enumerate(edges(n, seed)):
        additions = [m + (1 << i) for m in masks]
        queried.update(masks)
        queried.update(additions)
        values = [(d[m], d[t]) for m, t in zip(masks, additions)]
        deltas = [b - a for a, b in values]
        features.append(
            dict(
                i=i,
                minpi=min((b >= threshold) - (a >= threshold) for a, b in values),
                min_delta=min(deltas),
                shapley=math.fsum(deltas) / 4,
            )
        )
    choices = dict(proposed(dict(alpha=0.95, features=features), seed))
    raw = choices["minpi"]
    allowed = raw if g[raw] - g[full] >= -epsilon else full
    prefix = list(dict.fromkeys([*sorted(queried), *choices.values()]))
    return prefix, allowed, raw


def forward_prefix(d, n, budget, seed):
    rng = Random(seed)
    parent = 0
    full = (1 << n) - 1
    result = [0, full]
    while parent < full:
        layer = [parent + (1 << i) for i in range(n) if not (parent >> i) & 1]
        if len(result) + len(layer) > budget:
            rng.shuffle(layer)
        result.extend(m for m in layer if m != full)
        if len(result) >= budget:
            return result[:budget]
        parent = min(layer, key=lambda m: (-d[m], m))
    return result


def pair(directory):
    raw = (directory / "plan.json").read_bytes()
    outcome = read_json((directory / "outcomes.json").read_bytes())
    require(
        sha256(raw).hexdigest() == outcome["plan_sha256"], f"{directory}: plan digest"
    )
    return read_json(raw), outcome


def compare_prior(old, rep, trace, result, d):
    p, out = old
    method = trace["method"]
    previous = next(s for s in p["records"][rep]["searches"] if s["method"] == method)
    previous_out = next(
        s for s in out["records"][rep]["fronts"] if s["method"] == method
    )
    for key in ("masks", "front", "initial", "discovery_hv"):
        match(trace[key], previous[key], f"prior.{method}.{key}")
    for key in ("scores", "test_hv"):
        match(result[key], previous_out[key], f"prior.{method}.{key}")
    utilities = p["log"]["discovery"]
    for m in trace["masks"]:
        match(d[m], utilities[str(m)], f"prior discovery {m}")


def audit_trace(trace, outcome, method, prefix, allowed, d, n, seen):
    masks = trace["masks"]
    require(all(type(m) is int and m in d for m in masks), f"{method}: unknown mask")
    require(
        len(masks) == len(set(masks)) == 8 * n + 2, f"{method}: distinct query budget"
    )
    require(masks[: len(prefix)] == prefix, f"{method}: screening prefix")
    require(
        all(not m & ~allowed for m in masks[len(prefix) :]), f"{method}: excluded group"
    )
    initial = envelope({m: d[m] for m in prefix}, n)[0]
    frozen, area = envelope({m: d[m] for m in masks}, n)
    match(
        trace,
        dict(
            method=method,
            initial=len(prefix),
            masks=masks,
            front=frozen,
            discovery_hv=area,
            initial_front=initial,
        ),
        method,
    )
    expected = dict(method=method)
    for score_key, hv_key, front in (
        ("scores", "test_hv", frozen),
        ("initial_scores", "initial_hv", initial),
    ):
        scores = score_table(outcome[score_key], n)
        require(list(scores) == front, f"{method}: altered test mask set {score_key}")
        for mask, value in scores.items():
            match(
                value,
                seen.setdefault(mask, value),
                f"{method}: repeated test mask {mask}",
            )
        expected[score_key] = outcome[score_key]
        expected[hv_key] = envelope(scores, n)[1]
    match(outcome, expected, f"test.{method}")


def check_fold(directory, prior, name, f, totals):
    p, out = pair(directory)
    n = p["n"]
    task = {
        "abalone": "regression",
        "diabetes": "regression",
        "isolet": "multiclass",
        "digits": "multiclass",
        "wine": "multiclass",
    }.get(name, "binary")
    require(type(n) is int and 8 <= n <= 100, "dimension")
    require(p["dataset"] == name and p["fold"] == f and p["task"] == task, "metadata")
    require(
        set(p)
        == {
            "dataset",
            "fold",
            "labels",
            "task",
            "folds_sha256",
            "discovery",
            "gate",
            "n",
            "budget",
            "rankings",
            "anchor",
            "records",
        },
        "plan fields",
    )
    require(
        len(p["folds_sha256"]) == 64 and len(bytes.fromhex(p["folds_sha256"])) == 32,
        "invalid fold digest",
    )
    require(len(set(p["labels"])) == len(p["labels"]) == n, "group labels")
    require(p["budget"] == 8 * n + 2, "budget")
    require(set(out) == {"plan_sha256", "records"}, "unexpected outcome fields")
    if name in ROWS:
        old = pair(prior / name / f"search-{f}")
        for field in (
            "dataset",
            "fold",
            "n",
            "task",
            "labels",
            "budget",
            "folds_sha256",
        ):
            match(p[field], old[0][field], f"prior {field}")
    if (directory / "folds.bin").exists():
        assignment = (directory / "folds.bin").read_bytes()
        require(sha256(assignment).hexdigest() == p["folds_sha256"], "fold digest")
        require(set(assignment) == set(range(5)), "five-way assignment")
    d, g = [score_table(p[k], n) for k in ("discovery", "gate")]
    full = (1 << n) - 1
    starts = {"plain": [0, full], **anchor_prefixes(d, n, p["anchor"])}
    require(set(p["rankings"]) == set(FILTERS), "ranking methods")
    for method, order in p["rankings"].items():
        match(sorted(order), list(range(n)), f"{method}.permutation")
        starts[method] = list(accumulate((1 << i for i in order), initial=0))
    queried, seen, gate_used = set(), {}, {full}
    for rep, rec, row in zip(range(3), p["records"], out["records"], strict=True):
        key = 731000 + DATASETS.index(name) * 1000 + 100 * f + 10 * rep
        require(rec["seed"] == row["seed"] == key, "schedule")
        require(
            set(rec) == {"seed", "searches"} and set(row) == {"seed", "fronts"},
            "schedule fields",
        )
        starts["minpi"], allowed, raw = minpi_prefix(
            d, g, n, key, 0.01 if task == "regression" else 0.005
        )
        gate_used.add(raw)
        starts["sfs"] = forward_prefix(d, n, p["budget"], key + 2)
        for method, trace, result in zip(
            METHODS, rec["searches"], row["fronts"], strict=True
        ):
            audit_trace(
                trace,
                result,
                method,
                starts[method],
                allowed if method == "minpi" else full,
                d,
                n,
                seen,
            )
            queried.update(trace["masks"])
            totals["searches"] += 1
            if name in ROWS and method in ("plain", "minpi"):
                compare_prior(old, rep, trace, result, d)
                totals["matched_prior_searches"] += 1
        totals["schedules"] += 1
    require(set(d) == queried and set(g) == gate_used, "unexplained utility queries")
    for u in (*d.values(), *g.values(), *seen.values()):
        require(
            u <= 1 + 1e-12 and (task == "regression" or u >= -1e-12),
            "utility outside range",
        )
    totals["plans"] += 1
    return p["folds_sha256"]


def verify(root=ROOT / "analysis" / "comparison", prior=ROOT / "analysis" / "runs"):
    totals = Counter()
    for name in DATASETS:
        digests = set()
        for f in range(5):
            directory = root / name / str(f)
            try:
                digests.add(check_fold(directory, prior, name, f, totals))
            except Exception as exc:
                raise ValueError(f"{directory}: {exc}") from exc
        require(len(digests) == 1, f"{name}: inconsistent assignments")
    match(
        dict(totals),
        dict(plans=50, schedules=150, searches=1650, matched_prior_searches=180),
        "comparison totals",
    )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "comparison")
    parser.add_argument("--prior", type=Path, default=ROOT / "analysis" / "runs")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.prior), sort_keys=True))
