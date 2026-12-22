"""Unpruned, backwards verification of the paired score-box study.

Only the two previous independent verification scripts are reused for the
baseline indices and Pareto distances. No code from the optimizer or the
experiment's aggregators is imported.
"""

import csv
import hashlib
import json
import math
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from verify_index import feature_scores, profiles
from verify_six import area, igd, pareto


ROOT = Path(__file__).resolve().parents[1] / "analysis"
OUT = ROOT / "regret"
TOL = 1e-12
BITS = [1 << i for i in range(8)]
PAIRS = [d for d in range(256) if d.bit_count() == 2]
CHALLENGES = list(permutations(PAIRS, 2))
INDEX = {a: i for i, a in enumerate(CHALLENGES)}
WEIGHTS = np.array([1 / 8] * 8 + [0.1])
COUNTS, ERROR = Counter(), Counter()


def ensure(ok, *info):
    if not ok:
        raise ValueError(info)


def compare(field, old, new, *info):
    err = abs(float(old) - float(new))
    ensure(err <= TOL, field, old, new, *info)
    ERROR[field] = max(ERROR[field], err)
    COUNTS[field] += 1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masks_by_layer():
    """Group masks as challenger only, incumbent only, or shared."""
    tables = []
    masks = np.arange(256)
    cardinality = np.array([s.bit_count() for s in range(256)])
    b, c = np.asarray(CHALLENGES).T
    left = (b[:, None] & masks) == 0
    right = (c[:, None] & masks) == 0
    for condition in (right & ~left, left & ~right, left & right):
        groups = []
        for j in range(9):
            row, mask = np.nonzero(condition & (cardinality == j))
            widths = np.bincount(row, minlength=len(CHALLENGES))
            table = np.full((len(CHALLENGES), max(1, max(widths))), 256)
            col = np.arange(len(mask)) - np.repeat(np.cumsum(widths) - widths, widths)
            table[row, col] = mask
            groups.append(table)
        tables.append(groups)
    return tables


GROUPS = masks_by_layer()


def layer_scores(values, group):
    extended = np.append(values, 0)
    return np.stack([extended[g].max(axis=1) for g in group], axis=1)


def all_challenges(lo, hi):
    """Backwards Bellman values conditioned on the incoming shared maximum.

    At each exact size, the maximum over shared masks can take every value
    between its lower and upper endpoint maxima. Use 0 for the empty layer.
    Exclusive scores always take their favorable endpoints. The objective is
    piecewise linear on cells cut out by these four sets of levels and the
    ordering of shared maxima. An extreme point uses only a boundary level.
    """
    a = np.maximum.accumulate(layer_scores(hi, GROUPS[0]), axis=1)
    b = np.maximum.accumulate(layer_scores(lo, GROUPS[1]), axis=1)
    low = layer_scores(lo, GROUPS[2])
    high = layer_scores(hi, GROUPS[2])

    def difference(z):
        return np.maximum(a, z) - np.maximum(b, z)

    # With budgets unlinked each term is monotone in the shared maximum.
    relaxed = np.maximum(
        difference(np.maximum.accumulate(low, axis=1)),
        difference(np.maximum.accumulate(high, axis=1)),
    )
    levels = np.sort(np.hstack((a, b, low, high)), axis=1)
    ensure((levels[:, 0] == 0).all(), "zero initial state")
    future = np.zeros_like(levels)
    for j in reversed(range(9)):
        reward = WEIGHTS[j] * (
            np.maximum(a[:, j, None], levels) - np.maximum(b[:, j, None], levels)
        )
        stay = np.where(levels >= low[:, j, None], reward + future, -np.inf)
        # An increase must be attainable in the current layer. Staying put
        # remains possible above the layer maximum.
        change = np.where(levels <= high[:, j, None], stay, -np.inf)
        suffix = np.maximum.accumulate(change[:, ::-1], axis=1)[:, ::-1]
        future = np.maximum(stay, suffix)
    return future[:, 0], (relaxed * WEIGHTS).sum(axis=1)


def risk_vector(values):
    return dict(
        zip(PAIRS, np.maximum(0, values.reshape(28, 27).max(axis=1)), strict=True)
    )


def selected(cost):
    threshold = min(cost.values()) + TOL
    return sorted(d for d, v in cost.items() if v <= threshold)


def check_risk(plan, lo, hi):
    exact, relaxed = all_challenges(lo, hi)
    risks = risk_vector(exact)
    bounds = risk_vector(relaxed)
    delta = relaxed - exact
    ensure(min(delta) >= -TOL and len(delta) == plan["total"] == 756, "unlinked bound")
    ensure(int((delta > TOL).sum()) == plan["strict"], "strict gaps")
    compare("largest_gap", plan["maxdiff"], max(delta))
    for d in PAIRS:
        compare("exact", plan["risks"][str(d)], risks[d], d)
        compare("relaxation", plan["relaxed"][str(d)], bounds[d], d)
        c = plan["rivals"][str(d)]
        compare("rival", risks[d], 0 if c == d else exact[INDEX[d, c]], d, c)
    best = min(risks.values())
    compare("optimum", plan["value"], best)
    ensure(
        selected(risks) == plan["selected"]
        and selected(bounds) == plan["relaxed_selected"],
        "minimizers",
    )
    compare("excess", plan["excess"], fmean(risks[d] for d in selected(bounds)) - best)
    cert = plan["certificate"]
    witness = [cert["scores"][str(s)] for s in range(256)]
    ensure(np.all((lo <= witness) & (witness <= hi)), "outside witness")
    b, c = cert["incumbent"], cert["challenger"]
    ensure(b in selected(risks) and c in PAIRS, "certificate masks")
    gap = area(witness, pareto(witness, c)) - area(witness, pareto(witness, b))
    compare("witness", gap, best)
    conditional = {b: min(risks[d] for d in PAIRS if d & b) for b in BITS}
    for bit, (p, q) in zip(BITS, plan["costs"], strict=True):
        compare("first_cost", p, conditional[bit] - best)
        compare(
            "second_cost",
            q,
            max(
                risks[other | bit] - conditional[other]
                for other in BITS
                if other != bit
            ),
        )
    COUNTS["directed_comparisons"] += len(exact)
    return risks, bounds


def anchors(center):
    path = [0]
    for _ in range(6):
        current = path[-1]
        candidates = [current + b for b in BITS if not b & current]
        path.append(max(candidates, key=lambda m: (center[m], -m)))
    decisions = {"sfs": [255 - path[6]]}
    bits = [b for b in BITS if not b & path[3]]
    quota = 0.95 * center[255]
    costs = {}
    for bit in bits:
        edges = [(center[s], center[s + bit]) for s in path[:4]]
        inc = edges[-1][1] - edges[-1][0]
        levels = sorted({v for pair in edges for v in pair})
        width = math.fsum(
            b - a
            for a, b in zip(levels, levels[1:])
            if any(x >= b > y for x, y in edges)
        )
        costs[bit] = dict(
            anchor=width - inc,
            no_penalty=-inc,
            single_quota=any(x >= quota > y for x, y in edges) - inc,
            max_drop=max([0] + [x - y for x, y in edges]) - inc,
        )
    for method in costs[bits[0]]:
        choose = sorted(bits, key=lambda b: (costs[b][method], b))
        decisions[method] = [sum(choose[3:])]
    return decisions


def policies(val, rank, center, risks, bounds):
    first, second = np.clip([val["first"], val["second"]], 0, 1).tolist()
    raw = [(x + y) / 2 for x, y in zip(val["first"], val["second"], strict=True)]
    features = list(feature_scores(raw, [min(1, max(0, v)) for v in raw]))
    p, q = profiles(center)
    costs = {d: {} for d in PAIRS}
    for d in PAIRS:
        i, h = [i for i, b in enumerate(BITS) if d & b]
        for field in ("minpi", "min_delta", "neg_width", "shapley", "banzhaf", "loo"):
            costs[d][field] = features[i][field] + features[h][field]
        costs[d].update(
            order0=p[i] + p[h],
            order1=q[i] + q[h],
            bound=min(p[i] + q[h], p[h] + q[i]),
            best6=-center[255 - d],
            coupled=risks[d],
            relaxed=bounds[d],
        )
    # Independently integrate the four validation envelopes by cardinality.
    for name, table in (
        ("joint_first", first),
        ("second", second),
        ("maximin", np.minimum(first, second).tolist()),
        ("joint", center),
    ):
        areas = {d: area(table, [s for s in range(256) if not s & d]) for d in PAIRS}
        best = max(areas.values())
        for d in PAIRS:
            costs[d][name] = best - areas[d]
    for row in costs.values():
        row["two_views"] = max(row["joint_first"], row.pop("second"))
    chosen = {
        field: selected({d: costs[d][field] for d in PAIRS}) for field in costs[3]
    }
    chosen["random"] = PAIRS
    chosen.update(anchors(center))
    if rank:
        ensure(rank["labels"] == val["labels"], "fit rank labels")
        for method in ("f_score", "mi", "ridge_coef", "extra_trees"):
            chosen[method] = [255 - sum(BITS[i] for i in rank["orders"][method][:6])]
    return chosen


def load_csv(path, fields):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for item in csv.DictReader(handle):
            key = tuple(item.pop(k) for k in fields)
            ensure(key not in rows, path, key)
            rows[key] = {
                k: float(v) for k, v in item.items() if k != "task" and v != ""
            }
    return rows


def mean(rows):
    return {k: fmean(r[k] for r in rows if k in r) for k in set().union(*rows)}


def outcomes(val, filename, y_raw, risks, bounds, center, lo, hi, predictions):
    y = np.clip(y_raw, 0, 1).tolist()
    reference = pareto(y, 0)
    delta = float(np.max(np.abs(np.asarray(y) - np.clip(y, lo, hi))))
    attainable = {d: area(y, [s for s in range(256) if not s & d]) for d in PAIRS}
    optimal = max(attainable.values())
    rows = {}
    for d in PAIRS:
        front = pareto(center, d)
        target = y_raw[255 - d]
        if predictions is None:
            perf = {"r2": target}
        else:
            perf = predictions[val["dataset"], str(val["fold"]), str(d)]
            compare("utility", perf.get("auc", perf.get("r2")), target)
        regret = optimal - attainable[d]
        ensure(regret <= risks[d] + 1.95 * delta + TOL, filename, d, "external bound")
        rows[d] = dict(
            box=risks[d],
            upper=bounds[d],
            attained=attainable[d],
            hv=area(y, front),
            igd_plus=igd(y, reference, front),
            front_size=len(front),
            regret=regret,
            exceed=regret > risks[d] + TOL,
            delta=delta,
            **perf,
        )
        ensure(rows[d]["hv"] <= rows[d]["attained"] + TOL, filename, d)
    return rows


def replay():
    lock = json.loads((OUT / "lock.json").read_bytes())
    ranks = ROOT / "all_metrics" / "orders.json"
    ensure(digest(ranks) == lock["orders"] and len(lock["plans"]) == 250, "lock")
    orders = {(r["dataset"], r["fold"]): r for r in json.loads(ranks.read_bytes())}
    predictions = load_csv(
        ROOT / "all_metrics" / "predictions.csv", ("dataset", "fold", "pair")
    )
    rows = {}
    checks = load_csv(OUT / "checks.csv", ("study", "dataset", "fold"))
    ensure(len(checks) == 250, "checks")
    for filename, h in lock["plans"].items():
        path = OUT / "plans" / filename
        ensure(h == digest(path), filename, "decision hash")
        plan = json.loads(path.read_bytes())
        source = OUT / plan["source"] / filename
        ensure(digest(source) == plan["validation_sha256"], filename, "input hash")
        val = json.loads(source.read_bytes())
        dataset, fold = val["dataset"], val["fold"]
        ensure(
            dataset == plan["dataset"]
            and fold == plan["fold"]
            and plan["task"] == val["task"],
            filename,
        )
        original = plan["source"] == "real"
        ensure(original == ((dataset, fold) in orders), filename)
        scores = np.clip([val["first"], val["second"]], 0, 1)
        ensure(scores.shape == (2, 256) and np.all(np.isfinite(scores)), filename)
        lo, hi = scores.min(0), scores.max(0)
        center = scores.mean(0).tolist()
        risks, bounds = check_risk(plan, lo, hi)
        chosen = policies(val, orders.get((dataset, fold)), center, risks, bounds)
        ensure(set(chosen) == set(plan["chosen"]), filename, "methods")
        for m, ds in chosen.items():
            ensure(ds == sorted(plan["chosen"][m]), filename, m, ds, plan["chosen"][m])
        COUNTS["decisions"] += len(chosen)
        if original:
            folder = ROOT / "index" / dataset / str(fold)
            ext = json.loads((folder / "outcomes.json").read_bytes())
            ensure(
                ext["plan_sha256"]
                == val["plan_sha256"]
                == digest(folder / "plan.json"),
                filename,
            )
            truth = [ext["test"][str(s)] for s in range(256)]
        else:
            ext = json.loads((OUT / "simulation" / filename).read_bytes())
            ensure(
                all(ext[k] == v for k, v in val.items()),
                filename,
                "simulated validation",
            )
            truth = ext["population"]
        values = outcomes(
            val,
            filename,
            truth,
            risks,
            bounds,
            center,
            lo,
            hi,
            predictions if original else None,
        )
        audit = checks["real" if original else dataset, dataset, str(fold)]
        for name in ("strict", "maxdiff", "calls", "total", "err", "value", "excess"):
            compare("checks", audit[name], plan[name], name, filename)
        delta = values[3]["delta"]
        compare("checks", audit["delta"], delta)
        compare("checks", audit["inside"], delta <= TOL)
        compare("checks", audit["inferior"], plan["excess"] > TOL)
        compare("checks", audit["changed"], chosen["coupled"] != chosen["relaxed"])
        for m, ds in chosen.items():
            key = ("real" if original else dataset, dataset, str(fold), m)
            rows[key] = dict(ties=len(ds), **mean([values[d] for d in ds]))
    return rows


def check_rows(title, fields, rows):
    saved = load_csv(OUT / (title + ".csv"), fields)
    ensure(set(rows) == set(saved), title, "row keys")
    for key, r in rows.items():
        if title == "macro" and key[0] == "real":
            r = {k: v for k, v in r.items() if k not in ("rmse", "mae")}
        ensure(set(r) == set(saved[key]), title, key, set(r) ^ set(saved[key]))
        for field, value in r.items():
            compare(title, saved[key][field], value, key, field)
            if title == "folds" and field in (
                "box",
                "upper",
                "regret",
                "igd_plus",
                "hv",
            ):
                compare("fold_" + field, saved[key][field], value, key)
    COUNTS[title + "_rows"] = len(rows)


def group(rows, remove):
    groups = {}
    for key, r in rows.items():
        groups.setdefault(key[:remove] + key[remove + 1 :], []).append(r)
    return {key: mean(items) for key, items in groups.items()}


def contrasts(rows, tasks):
    result = {}
    for study in ("real", "independent", "substitutes"):
        source = tasks if study == "real" else rows
        units = {k[:-1] for k in source if k[0] == study}
        methods = {k[-1] for k in source if k[0] == study}
        ensure(len(units) == (10 if study == "real" else 100), "units", study)
        for method in methods:
            for field in ("regret", "box", "hv", "igd_plus"):
                series = [source[*k, method][field] for k in units]
                paired = [
                    source[*k, "coupled"][field] - source[*k, method][field]
                    for k in units
                ]
                losses = [-d if field == "hv" else d for d in paired]
                summary = dict(
                    delta=fmean(paired),
                    q90=float(np.quantile(series, 0.9)),
                    wins=sum(d < -TOL for d in losses),
                    ties=sum(abs(d) <= TOL for d in losses),
                    losses=sum(d > TOL for d in losses),
                )
                if study != "real":
                    summary["se"] = stdev(float(d) for d in paired) / math.sqrt(
                        len(paired)
                    )
                result[study, field, method] = summary
    return result


def main():
    rows = replay()
    check_rows("folds", ("study", "dataset", "fold", "method"), rows)
    tasks = group(rows, 2)
    check_rows("by_task", ("study", "dataset", "method"), tasks)
    macro = group(tasks, 1)
    check_rows("macro", ("study", "method"), macro)
    check_rows("contrasts", ("study", "metric", "other"), contrasts(rows, tasks))
    result = dict(
        verified=True,
        tolerance=TOL,
        counts=COUNTS,
        max_abs_error=ERROR,
        solver="Backward recursion on shared layer maxima with explicit lower endpoints. Every oriented challenge is evaluated without pruning.",
        scope="Replayed from validation tables, archived fit-only rankings, test scores, prediction records and population utilities. No new model fits.",
        sha256={
            f: digest(OUT / f)
            for f in (
                "lock.json",
                "folds.csv",
                "by_task.csv",
                "macro.csv",
                "checks.csv",
                "contrasts.csv",
            )
        },
    )
    (OUT / "audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(COUNTS)
    print(ERROR)


if __name__ == "__main__":
    main()
