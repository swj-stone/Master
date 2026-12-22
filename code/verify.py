"""Independently audit all 90 frozen experiments, using only the standard library.

Run from Icomp with `python code/verify.py`. The audit treats logged utility
values as observations. It checks decisions and derived quantities, without
refitting models or interpreting a hash as proof of the order of execution.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROWS = dict(
    spambase=4601,
    madelon=2600,
    isolet=7797,
    gisette=7000,
    credit_card_fraud=284807,
    abalone=4177,
)
MODES = ("exact", "tree", "search")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected, tag):
    """Check complete schemas as well as values, without Python's True == 1."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{tag}: expected object")
        require(
            actual.keys() == expected.keys(),
            f"{tag}: unexpected fields {actual.keys() ^ expected.keys()}",
        )
        for key, value in expected.items():
            match(actual[key], value, f"{tag}.{key}")
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected), f"{tag}: length"
        )
        for j, value in enumerate(expected):
            match(actual[j], value, f"{tag}[{j}]")
    elif type(expected) is float:
        require(
            type(actual) in (int, float)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{tag}: {actual} != {expected}",
        )
    else:
        require(
            type(actual) is type(expected) and actual == expected,
            f"{tag}: {actual} != {expected}",
        )


def unique_fields(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON field")
    return result


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def score_table(table, n):
    values = {int(k): u for k, u in table.items()}
    for m, u in values.items():
        require(0 <= m < 1 << n and str(m) in table, "invalid mask")
        require(type(u) in (float, int) and math.isfinite(u), "invalid utility")
    require(len(values) == len(table), "mask alias")
    return values


def envelope(scores, n):
    """Integrate the best achieved utility at each cardinality cap."""
    best = {}
    for m, u in scores.items():
        k = m.bit_count()
        best[k] = min(best.get(k, (math.inf, 0)), (-min(1, max(0, u)), m))
    masks, area, high = [], 0.0, -1.0
    for k in range(n + 1):
        if k in best and -best[k][0] > high:
            high = -best[k][0]
            masks.append(best[k][1])
        if masks:
            area += (0.1 + high) * (1 / n if k < n else 0.1)
    return masks, area


def edges(n, seed):
    if seed is None:
        return [[s for s in range(1 << n) if (s >> i) % 2 == 0] for i in range(n)]
    rng = random.Random(seed)
    result = [[] for _ in range(n)]
    for _ in range(4):
        order = rng.sample(range(n), n)
        for j, i in enumerate(order):
            result[i].append(sum(1 << b for b in order[:j]))
    return result


def replay_game(d, g, preds, alpha, exact, needed):
    n = len(preds)
    full = (1 << n) - 1
    quota = d[full] * alpha
    require(quota > 0, "nonpositive discovery baseline")
    q2 = g[full] * alpha if g[full] > 0 else None
    rows = []
    for i, subsets in enumerate(preds):
        bit = 1 << i
        changes, weights, margins, hits = [], [], [], []
        for s in subsets:
            a, b = d[s], d[s + bit]
            changes.append((b >= quota) - (a >= quota))
            weights.append(1 / (n * math.comb(n - 1, s.bit_count())) if exact else 0.25)
            margins.append(b - a)
            if a >= quota > b:
                hits.append((min(a - quota, quota - b), -s, weights[-1]))
        row = dict(
            i=i,
            minpi=min(changes),
            min_delta=min(margins),
            hits=len(hits),
            shapley=math.fsum(x * w for x, w in zip(margins, weights)),
        )
        if exact:
            row.update(
                banzhaf=math.fsum(margins) / len(margins),
                loo=d[full] - d[full - bit],
                permutation_mass=math.fsum(t[2] for t in hits),
                uniform_mass=len(hits) / len(margins),
            )
        if hits:
            slack, negative, _ = max(hits)
            s = -negative
            needed.update((s, s + bit))
            row.update(
                witness=s,
                slack=slack,
                before=d[s],
                after=d[s + bit],
                gate_before=g[s],
                gate_after=g[s + bit],
                repeats=None if q2 is None else g[s] >= q2 > g[s + bit],
            )
        rows.append(row)
    return dict(alpha=alpha, quota=quota, gate_quota=q2, features=rows)


def proposed(game, seed):
    rows = game["features"]
    n = len(rows)
    full = (1 << n) - 1
    harmful = sum(1 << r["i"] for r in rows if r["minpi"] < 0)
    yield "minpi", full - harmful
    if game["alpha"] != 0.95:
        return
    k = harmful.bit_count()
    methods = ["min_delta", "shapley"] + (["banzhaf", "loo"] if seed is None else [])
    for method in methods:
        ranked = sorted(rows, key=lambda r: r[method])
        yield method, full - sum(1 << r["i"] for r in ranked[:k])
    draws = (
        combinations(range(n), k)
        if seed is None
        else [random.Random(seed + 1).sample(range(n), k)]
    )
    for draw in draws:
        yield "random", full - sum(1 << b for b in draw)


def audit_search(rec, result, runs, d, n, queried, register, totals):
    budget = 8 * n + 2
    for (method, prefix, allowed), trace, outcome in zip(
        runs, rec["searches"], result["fronts"], strict=True
    ):
        masks = trace["masks"]
        feasible_seen = sum(not (m & ~allowed) for m in prefix)
        count = min(budget, len(prefix) + (1 << allowed.bit_count()) - feasible_seen)
        require(
            len(masks) == len(set(masks)) == count, f"{method}: budget or duplicates"
        )
        require(
            all(type(m) is int and m in d for m in masks), f"{method}: unknown masks"
        )
        require(masks[: len(prefix)] == prefix, f"{method}: different prefix")
        require(
            all(m & ~allowed == 0 for m in masks[len(prefix) :]),
            f"{method}: restricted search used excluded bits",
        )
        queried.update(masks)
        front, area = envelope({m: d[m] for m in masks}, n)
        match(
            trace,
            dict(
                method=method,
                allowed=allowed,
                initial=len(prefix),
                queries=count,
                masks=masks,
                front=front,
                discovery_hv=area,
            ),
            method,
        )
        scores = score_table(outcome["scores"], n)
        require(list(scores) == front, f"{method}: test masks differ from frozen front")
        for m, value in scores.items():
            register(m, value)
        match(
            outcome,
            dict(
                method=method, test_hv=envelope(scores, n)[1], scores=outcome["scores"]
            ),
            f"test.{method}",
        )
        totals["searches"] += 1
        totals["exhausted_before_budget"] += int(count < budget)


def audit_records(p, out, seed, totals):
    n, eps, exact = p["n"], p["epsilon"], p["mode"] != "search"
    full = (1 << n) - 1
    require(set(p["log"]) == {"discovery", "gate"}, "unexpected query role")
    d, g = [score_table(p["log"][role], n) for role in ("discovery", "gate")]
    base = out["full_test"]
    observed, needed, queried = {}, {full}, set()

    def register(mask, value):
        require(
            type(value) in (int, float) and math.isfinite(value), "invalid test utility"
        )
        match(value, observed.setdefault(mask, float(value)), f"test mask {mask}")

    register(full, base)
    if exact:
        queried = set(range(256))
        require(
            set(d) == queried and score_table(p["scores"], n) == d, "incomplete table"
        )
        area = envelope(d, n)[1]
        match(p["full_hv"], area, "full_hv")
        quotas = (0.85, 0.90, 0.95, 0.99)
        losses = {}

        def loss(mask):
            if mask not in losses:
                subset = {m: u for m, u in d.items() if m | mask == mask}
                losses[mask] = area - envelope(subset, n)[1]
                require(
                    losses[mask] >= -1e-12, "restricted front exceeds full frontier"
                )
            return losses[mask]
    else:
        require(p["budget"] == 8 * n + 2 and p["draws"] == 4, "search configuration")
        quotas = (0.95,) * 3
    for j, (alpha, rec, result) in enumerate(
        zip(quotas, p["records"], out["records"], strict=True)
    ):
        key = None if exact else seed + 10 * j
        preds = edges(n, key)
        game = replay_game(d, g, preds, alpha, exact, needed)
        match(rec["game"], game, f"game[{j}]")
        totals["witnesses"] += sum(r["minpi"] < 0 for r in game["features"])
        proposals = list(proposed(game, key))
        if exact:
            require(
                set(rec) == {"game", "decisions"} and result["fronts"] == [],
                "unexpected exact search results",
            )
        else:
            require(rec["seed"] == key, "search seed")
            edges_used = {
                m for i, ss in enumerate(preds) for s in ss for m in (s, s + (1 << i))
            }
            prefix = list(dict.fromkeys(sorted(edges_used) + [m for _, m in proposals]))
            loo = [full - (1 << i) for i in range(n)]
            candidate = sum(1 << i for i, m in enumerate(loo) if d[m] < d[full])
            leave = list(dict.fromkeys([0, full, *loo, candidate]))
            proposals.append(("loo_auto", candidate))
        decisions = []
        for (name, raw), policy in zip(proposals, result["policies"], strict=True):
            needed.add(raw)
            change = g[raw] - g[full]
            kept = full if change < -eps else raw
            row = dict(
                method=name,
                raw=raw,
                gate_delta=change,
                kept=kept,
                proposed=n - raw.bit_count(),
                removed=n - kept.bit_count(),
            )
            if exact:
                row.update(raw_loss=loss(raw), loss=loss(kept))
            decisions.append(row)
            delta = policy["delta"]
            require(type(delta) in (float, int), "test delta must be numeric")
            register(kept, base + delta)
            match(
                policy, dict(**row, delta=delta, breach=delta < -eps), f"policy.{name}"
            )
            totals["policy_rows"] += 1
        match(rec["decisions"], decisions, f"decisions[{j}]")
        require(
            set(result) == {"alpha", "policies", "fronts"} and result["alpha"] == alpha,
            "unexpected outcome schema or alpha",
        )
        if not exact:
            runs = [
                ("plain", [0, full], full),
                ("paths", prefix, full),
                ("loo_auto", leave, decisions[-1]["kept"]),
            ]
            runs.extend((row["method"], prefix, row["kept"]) for row in decisions[:-1])
            audit_search(rec, result, runs, d, n, queried, register, totals)
    require(
        queried == set(d) and needed == set(g), "unexplained or missing utility queries"
    )
    for value in (*d.values(), *g.values(), *observed.values()):
        require(
            value <= 1 + 1e-12 and (p["task"] == "regression" or value >= -1e-12),
            "outside utility range",
        )


def verify(root):
    totals = Counter()
    for dataset_id, (name, size) in enumerate(ROWS.items()):
        with (ROOT / "data" / "raw" / f"{name}.csv").open(encoding="utf-8-sig") as f:
            columns = next(csv.reader(f))[:-1]
        folder = root / name
        assignment = (folder / "exact-0" / "folds.bin").read_bytes()
        require(
            len(assignment) == size and set(assignment) == set(range(5)),
            f"{name}: folds",
        )
        task = {"abalone": "regression", "isolet": "multiclass"}.get(name, "binary")
        for f in range(5):
            test, gate, discovery, a, b = [
                assignment.count((f + j) % 5) for j in range(5)
            ]
            counts = dict(fit=a + b, discovery=discovery, gate=gate, test=test)
            for mode in MODES:
                path = folder / f"{mode}-{f}"
                try:
                    require(
                        (path / "folds.bin").read_bytes() == assignment, "fold drift"
                    )
                    raw = (path / "plan.json").read_bytes()
                    p = read_json(raw)
                    out = read_json((path / "outcomes.json").read_bytes())
                    require(
                        set(out) == {"plan_sha256", "full_test", "records"},
                        "outcome schema",
                    )
                    require(
                        out["plan_sha256"] == hashlib.sha256(raw).hexdigest(),
                        "wrong plan hash",
                    )
                    meta = dict(
                        dataset=name,
                        mode=mode,
                        fold=f,
                        task=task,
                        counts=counts,
                        learner="tree" if mode == "tree" else "ridge",
                        n=min(len(columns), 100) if mode == "search" else 8,
                        folds_sha256=hashlib.sha256(assignment).hexdigest(),
                        epsilon=0.01 if name == "abalone" else 0.005,
                    )
                    match({k: p[k] for k in meta}, meta, "metadata")
                    labels = p["labels"]
                    require(
                        len(labels) == p["n"]
                        and labels == [c for c in columns if c in labels],
                        "invalid panel labels",
                    )
                    groups, cursor = [], 0
                    for label in labels:
                        width = 3 if name == "abalone" and label == "Sex" else 1
                        groups.append(list(range(cursor, cursor + width)))
                        cursor += width
                    match(p["groups"], groups, "feature groups")
                    if mode == "exact":
                        exact_labels = labels
                    elif mode == "tree":
                        require(labels == exact_labels, "learner panel mismatch")
                    else:
                        require(set(exact_labels) <= set(labels), "panel nesting")
                    audit_records(p, out, 731000 + 1000 * dataset_id + 100 * f, totals)
                    totals["plans"] += 1
                except Exception as exc:
                    raise ValueError(f"{path}: {exc}") from exc
    require(
        totals["plans"] == 90 and totals["searches"] == 630, "incomplete experiment"
    )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "analysis" / "runs",
        help="directory written by run.py",
    )
    print(json.dumps(verify(parser.parse_args().output), sort_keys=True))
