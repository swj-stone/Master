"""Replay the eight-group study from its two score vectors per rotation.

This standard-library verifier uses intersections of threshold-winning sets.
It does not call the experiment's implementations of indices, fronts or HV.
"""

import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations, groupby
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1] / "analysis"
OUT = ROOT / "index"
ORIGINAL = ("spambase", "madelon", "isolet", "gisette", "credit_card_fraud", "abalone")
DATA = ORIGINAL + ("breast_cancer", "wine", "diabetes", "digits")
N, FULL, TOL = 8, 255, 1e-12
MASKS = range(FULL + 1)
BITS = [1 << i for i in range(N)]
WEIGHTS = [1 / N] * N + [0.1]
COUNTS = Counter()
ERROR = Counter()


def check(condition, *details):
    if not condition:
        raise ValueError(details)


def compare(kind, observed, expected):
    difference = abs(float(observed) - float(expected))
    check(difference <= TOL, kind, observed, expected)
    ERROR[kind] = max(ERROR[kind], difference)
    COUNTS[kind] += 1


def compare_row(kind, observed, expected):
    for key, value in expected.items():
        compare(kind, observed[key], value)


def records(folder):
    raw = (folder / "plan.json").read_bytes()
    result = json.loads((folder / "outcomes.json").read_bytes())
    check(hashlib.sha256(raw).hexdigest() == result["plan_sha256"], folder)
    return json.loads(raw), result


def old_records(name, rotation, plan, test):
    if name in ORIGINAL:
        folder = ROOT / "runs" / name / f"exact-{rotation}"
        p, o = records(folder)
        check(p["labels"] == plan["labels"] and p["groups"] == plan["groups"], folder)
        check(
            hashlib.sha256((folder / "folds.bin").read_bytes()).hexdigest()
            == p["folds_sha256"],
            folder,
        )
        compare_row("original_discovery", plan["scores"], p["scores"])
        compare("original_test_full", test[FULL], o["full_test"])
        for game in o["records"]:
            for policy in game["policies"]:
                compare(
                    "original_test_delta",
                    test[policy["kept"]] - test[FULL],
                    policy["delta"],
                )
    else:
        folder = ROOT / "comparison" / name / str(rotation)
        p, o = records(folder)
        chosen = sorted(p["rankings"]["f_score"][:N])
        check(plan["labels"] == [p["labels"][i] for i in chosen], folder)
        old_test = {
            m: u
            for r in o["records"]
            for a in r["fronts"]
            for m, u in a["scores"].items()
        }
        for s in MASKS:
            key = str(sum(1 << col for i, col in enumerate(chosen) if s & BITS[i]))
            if key in p["discovery"]:
                compare(
                    "additional_discovery_overlap",
                    plan["scores"][str(s)],
                    p["discovery"][key],
                )
            if key in old_test:
                compare("additional_test_overlap", test[s], old_test[key])
    check(plan["folds_sha256"] == p["folds_sha256"], folder)
    COUNTS["prior_rotations"] += 1


def profiles(clipped):
    """For each threshold cell collect the features in every remaining winner.

    For order one repeat with each possible prior withdrawal. An empty winning
    family contributes no pivotal features. Threshold atoms have zero measure.
    """
    total = [[[] for _ in BITS] for _ in range(2)]
    order = sorted(MASKS, key=clipped.__getitem__, reverse=True)
    for j, weight in enumerate(WEIGHTS):
        eligible = [s for s in order if s.bit_count() <= j and clipped[s] > 0]
        blocks = [(q, list(w)) for q, w in groupby(eligible, key=clipped.__getitem__)]
        common = {d: None for d in [0] + BITS}
        limits = [q for q, _ in blocks][1:] + [0]
        for (q, newcomers), lower in zip(blocks, limits):
            for d, previous in common.items():
                intersection = previous
                for s in newcomers:
                    if not (s & d):
                        intersection = s if intersection is None else intersection & s
                common[d] = intersection
            possible = 0
            for intersection in common.values():
                possible |= intersection or 0
            for r, pivotal in enumerate([common[0], possible]):
                for i, b in enumerate(BITS):
                    if b & pivotal:
                        total[r][i].append(weight * (q - lower))
    return [[math.fsum(terms) for terms in row] for row in total]


def feature_scores(raw, clipped):
    a, b = profiles(clipped)
    quota = 0.95 * raw[FULL]
    check(quota > 0, "quota")
    levels = sorted(set(clipped) | {0})
    for i, bit in enumerate(BITS):
        before = [s for s in MASKS if not s & bit]
        diff = {s: raw[s + bit] - raw[s] for s in before}
        binary = [int(raw[s + bit] >= quota) - int(raw[s] >= quota) for s in before]
        width = math.fsum(
            hi - lo
            for lo, hi in zip(levels, levels[1:])
            if any(clipped[s] >= hi > clipped[s + bit] for s in before)
        )
        yield dict(
            minpi=min(binary),
            min_delta=min(diff.values()),
            neg_width=-width,
            shapley=fmean(
                fmean(diff[s] for s in before if s.bit_count() == k) for k in range(N)
            ),
            banzhaf=fmean(diff.values()),
            loo=diff[FULL - bit],
            order0=a[i],
            order1=b[i],
        )


def representative(utilities, d):
    candidates = [s for s in MASKS if not s & d]
    best = [
        max(
            (s for s in candidates if s.bit_count() <= j),
            key=lambda s: (utilities[s], -s.bit_count(), -s),
        )
        for j in range(N + 1)
    ]
    return list(dict.fromkeys(best))


def volume(utilities, allowed):
    check(0 in allowed, "empty model missing")
    return math.fsum(
        w * (0.1 + max(utilities[s] for s in allowed if s.bit_count() <= j))
        for j, w in enumerate(WEIGHTS)
    )


def rotation(name, f):
    folder = OUT / name / str(f)
    p, o = records(folder)
    check(p["dataset"] == name and p["fold"] == f, folder)
    check(len(p["scores"]) == len(o["test"]) == 256, folder)
    raw = [p["scores"][str(s)] for s in MASKS]
    test = [o["test"][str(s)] for s in MASKS]
    check(all(map(math.isfinite, raw + test)), folder)
    old_records(name, f, p, test)
    x, y = [[min(1, max(0, z)) for z in row] for row in [raw, test]]
    base = representative(x, 0)
    check(base == p["base"], folder)
    frozen = volume(y, base)
    compare("base_hv", o["base_hv"], frozen)
    dx, dy = volume(x, MASKS), volume(y, MASKS)
    features = list(feature_scores(raw, x))
    for i, (row, saved) in enumerate(zip(features, p["features"], strict=True)):
        check(saved["i"] == i, folder)
        compare_row("features", saved, row)
        without = [s for s in MASKS if not s & BITS[i]]
        compare("order0_identity", row["order0"], dx - volume(x, without))
        check(row["order0"] <= row["order1"] + TOL, folder)
    pairs = {r["pair"]: r for r in p["pairs"]}
    check(len(pairs) == len(p["pairs"]) == len(o["losses"]) == 28, folder)
    costs, losses, identical, pair_rows = {}, {}, {}, {}
    for i, h in combinations(range(N), 2):
        d = BITS[i] + BITS[h]
        keep = [s for s in MASKS if not s & d]
        masks = representative(x, d)
        check(
            pairs[d]["front"] == masks and (pairs[d]["i"], pairs[d]["h"]) == (i, h),
            folder,
            d,
        )
        identical[d] = masks == base
        a, b = features[i], features[h]
        lower = max(a["order0"], b["order0"])
        upper = min(a["order1"] + b["order0"], a["order0"] + b["order1"])
        joint = dx - volume(x, keep)
        check(lower - TOL <= joint <= upper + TOL, folder, d)
        costs[d] = {method: a[method] + b[method] for method in a}
        costs[d].update(random=0, bound=upper, joint=joint)
        compare_row("pair_costs", pairs[d], costs[d])
        compare_row(
            "pair_bounds",
            pairs[d],
            dict(lower=lower, interaction=joint - costs[d]["order0"]),
        )
        losses[d] = dict(
            realized=frozen - volume(y, masks),
            discovery=joint,
            diagnostic=dy - volume(y, keep),
        )
        compare_row("losses", o["losses"][str(d)], losses[d])
        pair_rows[name, str(f), str(d)] = dict(
            i=i,
            h=h,
            lower=lower,
            interaction=joint - costs[d]["order0"],
            **costs[d],
            **losses[d],
        )
    methods = set(next(iter(costs.values())))
    check(methods == set(p["selected"]) == set(o["metrics"]), folder)
    rows = {}
    for method in methods:
        best = min(row[method] for row in costs.values())
        tied = sorted(d for d, cost in costs.items() if cost[method] - best <= TOL)
        check(tied == sorted(p["selected"][method]), folder, method)
        row = {key: fmean(losses[d][key] for d in tied) for key in losses[tied[0]]}
        row["ties"] = len(tied)
        compare_row("method_results", o["metrics"][method], row)
        realized = [losses[d]["realized"] for d in tied]
        row.update(
            identical=fmean(identical[d] for d in tied),
            zero_loss=fmean(costs[d]["joint"] <= TOL for d in tied),
            fixed_tie=realized[0],
            worst_tie=max(realized),
            best_tie=min(realized),
        )
        rows[name, str(f), method] = row
    COUNTS.update(
        rotations=1, representatives=29, pair_certificates=28, selected_sets=len(rows)
    )
    feature_rows = {
        (name, str(f), str(i), p["labels"][i]): r for i, r in enumerate(features)
    }
    return rows, feature_rows, pair_rows


def csv_check(filename, keys, expected):
    with (OUT / filename).open(encoding="utf-8", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            check(key not in seen, filename, key)
            seen.add(key)
            compare_row(filename, row, expected[key])
        check(seen == set(expected), filename)


def average(rows):
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def main():
    folds, features, pairs = {}, {}, {}
    for name in DATA:
        for f in range(5):
            r, a, b = rotation(name, f)
            folds.update(r)
            features.update(a)
            pairs.update(b)
    csv_check("features.csv", ("dataset", "fold", "i", "group"), features)
    csv_check("pairs.csv", ("dataset", "fold", "pair"), pairs)
    gaps = [r["bound"] - r["joint"] for r in pairs.values()]
    details = dict(
        features=len(features),
        pairs=len(pairs),
        both_singletons_zero=sum(r["lower"] <= TOL for r in pairs.values()),
        hidden_pair_loss=sum(r["lower"] <= TOL < r["joint"] for r in pairs.values()),
        positive_interaction=sum(r["interaction"] > TOL for r in pairs.values()),
        negative_interaction=sum(r["interaction"] < -TOL for r in pairs.values()),
        upper_tight=sum(abs(g) <= TOL for g in gaps),
        bound_zero=sum(r["bound"] <= TOL for r in pairs.values()),
        joint_zero=sum(r["joint"] <= TOL for r in pairs.values()),
        mean_slack=fmean(gaps),
        max_slack=max(gaps),
        zero_first=sum(r["order0"] <= TOL for r in features.values()),
        revealed=sum(r["order0"] <= TOL < r["order1"] for r in features.values()),
        affected=sum(r["order1"] - r["order0"] > TOL for r in features.values()),
    )
    compare_row(
        "diagnostics.json", json.loads((OUT / "diagnostics.json").read_bytes()), details
    )
    methods = sorted({method for _, _, method in folds})
    by = {
        (name, m): average([folds[name, str(f), m] for f in range(5)])
        for m in methods
        for name in DATA
    }
    macro = {(m,): average([by[name, m] for name in DATA]) for m in methods}
    csv_check("folds.csv", ("dataset", "fold", "method"), folds)
    csv_check("by_task.csv", ("dataset", "method"), by)
    csv_check("macro.csv", ("method",), macro)
    contrasts = {}
    for metric in ("realized", "discovery", "diagnostic", "fixed_tie"):
        for ref in methods:
            if ref == "bound":
                continue
            diff = [by[name, ref][metric] - by[name, "bound"][metric] for name in DATA]
            loo = [fmean(diff[:i] + diff[i + 1 :]) for i in range(len(DATA))]
            contrasts[metric, ref] = dict(
                mean=fmean(diff),
                median=median(diff),
                wins=sum(x > TOL for x in diff),
                losses=sum(x < -TOL for x in diff),
                ties=sum(abs(x) <= TOL for x in diff),
                omit_low=min(loo),
                omit_high=max(loo),
            )
    csv_check("contrasts.csv", ("metric", "reference"), contrasts)
    report = dict(
        verified=True,
        absolute_tolerance=TOL,
        scope="Replay from saved score vectors. No model refits or timestamps verified.",
        algorithm="Threshold-wise intersections over every prior withdrawal of size zero or one.",
        counts=COUNTS,
        maximum_absolute_difference=ERROR,
        inputs_sha256={
            str(path.relative_to(OUT).as_posix()): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(OUT.glob("*/*/*.json"))
            if path.name in {"plan.json", "outcomes.json"}
        },
    )
    (OUT / "verified.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(dict(COUNTS))
    print(dict(ERROR))


if __name__ == "__main__":
    main()
