"""Independent replay of two-deletion menu risks from the benchmark tables.

Run from Icomp with ../venv/Scripts/python.exe -B code/dispatch_audit.py.
Only NumPy and the independent cohort table verifier are imported. No
production solver, prediction or reporting routines are used.
"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from cohort_audit import (
    BITS,
    DATA,
    EPS,
    PAIRS,
    WEIGHTS,
    decisions,
    layout,
    minima,
    require,
    segment,
    sums,
    unique_keys,
)

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "dispatch"
REGIMES = ("pc", "random")
HALF = Fraction(1, 2)
ZERO, ONE = Fraction(0), Fraction(1)


def table(source):
    scores = np.asarray([source["first"], source["second"]], dtype=float)
    require(
        scores.shape == (2, 256) and np.all((0 <= scores) & (scores <= 1)),
        "expected two bounded score vectors",
    )
    return scores


def intervals(lines, masks):
    """Intersect linear inequalities for each candidate model.

    Pointwise dominated lines can never win on an open interval. Among
    coincident lines the smallest size and then mask wins. A singleton
    winning set cannot supply either one-sided limit.
    """
    preferred = {}
    for mask in sorted(masks, key=lambda m: (m.bit_count(), m)):
        preferred.setdefault(lines[mask], mask)
    possible = [
        (a, b, m)
        for (a, b), m in preferred.items()
        if not any(x >= a and y >= b and (x > a or y > b) for x, y in preferred)
    ]
    spans = []
    for a, b, m in possible:
        lo, hi = ZERO, ONE
        for x, y, k in possible:
            if k == m:
                continue
            # (1-t)(a-x) + t(b-y) >= 0.
            crossing = (a - x) / ((a - x) - (b - y))
            if a < x:
                lo = max(lo, crossing)
            else:
                hi = min(hi, crossing)
        if lo < hi:
            spans.append((lo, hi, m))
    spans.sort()
    require(
        spans
        and spans[0][0] == ZERO
        and spans[-1][1] == ONE
        and all(left[1] == right[0] for left, right in zip(spans, spans[1:])),
        "invalid intervals",
    )
    return spans


def menus(validation):
    """Disjoint intervals and all nine spending decisions on each."""
    lines = [(Fraction(float(a)), Fraction(float(b))) for a, b in validation.T]
    out = {}
    for d in PAIRS:
        available = [m for m in range(256) if not m & d]
        spans = [
            intervals(lines, [m for m in available if m.bit_count() <= j])
            for j in range(7)
        ]
        cuts = sorted({lo for row in spans for lo, _, _ in row} | {ONE})
        out[d] = []
        for start, end in zip(cuts, cuts[1:]):
            # The representative lies strictly inside each interval. All
            # budgets switch simultaneously at a shared boundary.
            middle = (start + end) / 2
            ids = tuple(
                next(m for lo, hi, m in row if lo < middle < hi) for row in spans
            )
            out[d].append((start, end, ids + (ids[-1],) * 2))
    return out


def stress(validation, external):
    """Evaluate all limiting gaps along with the fixed menu and oracle.

    Between validation changes the frozen test payoff is affine. The best
    competing deletion's test payoff is convex, so the supremum of the gap
    on that interval is the greater of its two limiting values.
    """
    locked = menus(validation)
    times = sorted({lo for row in locked.values() for lo, _, _ in row} | {HALF, ONE})
    ids = {t: i for i, t in enumerate(times)}
    grid = np.asarray(times, dtype=float)
    x, y = external
    scores = x[:, None] * (1 - grid) + y[:, None] * grid
    # One common deletion across budgets. Use direct maxima within each
    # budget and then maximize the integrated score across deletions.
    layers = layout(PAIRS)[2]
    best = sum(
        w * scores[m].max(axis=1) for w, m in zip(WEIGHTS, layers, strict=True)
    ).max(axis=0)
    oracle = segment(external)[0]

    def loss(t, models):
        j = ids[t]
        return float(best[j]) - fsum(
            w * scores[m, j] for w, m in zip(WEIGHTS, models, strict=True)
        )

    values, witnesses = {}, {}
    for d, optimum in zip(PAIRS, oracle, strict=True):
        points = []
        row = locked[d]
        for lo, hi, models in row:
            points.append((float(lo), "right", loss(lo, models)))
            points.append((float(hi), "left", loss(hi, models)))
        # At an exact midpoint switch the rule takes the right interval.
        mid_menu = next(m for lo, hi, m in row if lo <= HALF < hi)
        policy = max(point[2] for point in points)
        fixed = max(loss(t, mid_menu) for t in (ZERO, ONE))
        mid = loss(HALF, mid_menu)
        require(max(optimum, mid) <= min(policy, fixed) + EPS, "impossible ordering", d)
        values[d] = dict(
            policy=policy,
            mid=mid,
            fixed=fixed,
            oracle=float(optimum),
            start=points[0][2],
            end=points[-1][2],
        )
        witnesses[d] = points
    return values, witnesses, locked


def additive(raw):
    """Worst excess of summed Banzhaf compared with the best pair per endpoint."""
    costs = []
    for endpoint in raw:
        features = [
            fsum(endpoint[m | b] - endpoint[m] for m in range(256) if not m & b) / 128
            for b in BITS
        ]
        pair_costs = np.array(sums(features))
        costs.append(pair_costs - pair_costs.min())
    return minima(np.maximum(*costs))


def compare(field, observed, reference, counts, errors):
    err = abs(float(observed) - float(reference))
    require(err <= EPS, field, observed, reference)
    errors[field] = max(errors.get(field, 0.0), err)
    counts[field] += 1


def penalties(risks):
    """Build a matrix by nomination (row) and distinct predecessor (column)."""
    both = np.full((8, 8), np.nan)
    for d, v in zip(PAIRS, risks, strict=True):
        i, j = [i for i, b in enumerate(BITS) if d & b]
        both[i, j] = both[j, i] = v
    initial = np.nanmin(both, axis=0)
    excess = both - initial
    return (
        np.nanmax(excess, axis=1),
        initial - initial.min(),
        np.nanmean(excess, axis=1),
    )


def check_backups(validation, result, single, values, plan, outcome, counts, errors):
    p1, p0, average = penalties(result[0])
    mid = validation.mean(axis=0)
    # A sign contrast over all masks yields each mean edge contribution.
    banzhaf = [
        fsum(x if mask & b else -x for mask, x in enumerate(mid)) / 128 for b in BITS
    ]
    scores = dict(
        p1=p1,
        p0=p0,
        mean=average,
        single=single,
        banzhaf=banzhaf,
        center=penalties(result[2])[0],
        uniform=np.zeros(8),
    )
    for method, cost in scores.items():
        ids = [i for i, v in enumerate(cost) if v <= min(cost) + EPS]
        require(sorted(plan["backups"][method]) == ids, "backup choice", method)
        counts["backup_choices"] += 1
    for key in ("policy", "fixed", "oracle"):
        risk = np.array([values[d][key] for d in PAIRS])
        fee = penalties(risk)[0]
        bound = np.ptp(risk - result[0])
        require(max(abs(fee - p1)) <= bound + EPS, "stability", key)
        for method, ids in plan["backups"].items():
            compare(
                "backup_" + key,
                outcome["backup"][method][key],
                fsum(fee[i] for i in ids) / len(ids),
                counts,
                errors,
            )
        if "stability" in outcome:
            details = outcome["stability"][key]
            compare("oscillation", details["oscillation"], bound, counts, errors)
            compare("backup_optimum", details["optimum"], min(fee), counts, errors)
            compare(
                "backup_mae", details["mae"], np.mean(abs(fee - p1)), counts, errors
            )


def check_game(validation, external, plan, outcome, counts, errors):
    values, witnesses, locked = stress(validation, external)
    saved = outcome["by_mask"]
    keys = set(map(str, PAIRS))
    require(set(saved) == keys, "incomplete deletion set")
    for d in PAIRS:
        row = saved[str(d)]
        for field, target in values[d].items():
            if field in ("start", "end") and field not in row:
                continue
            compare(field, row[field], target, counts, errors)
        # For boundary ties any maximizing side is valid. A switch can be
        # much closer than EPS to another one, so compare its rounded t
        # exactly and keep all candidate rational cuts with that encoding.
        t, side = row["t"], row["side"]
        require(
            isfinite(t) and 0 <= t <= 1 and side in ("right", "left"), "bad witness", d
        )
        hits = [
            loss
            for time, direction, loss in witnesses[d]
            if time == t and direction == side
        ]
        require(hits, "witness is not a valid boundary", d, t, side)
        compare("witness", max(hits), values[d]["policy"], counts, errors)
        counts["intervals"] += len(locked[d])
    result = segment(validation)
    choices, single, _ = decisions(validation, result)
    for d, v in zip(PAIRS, result[0], strict=True):
        values[d]["validation"] = v
    choices.update(uniform=list(PAIRS), robust_banzhaf=additive(validation))
    for key, expected in choices.items():
        chosen = plan["chosen"][key]
        require(
            all(type(d) is int for d in chosen) and sorted(chosen) == expected,
            "wrong decision",
            key,
            chosen,
            expected,
        )
        counts["choices_" + key] += 1
        if "metrics" in outcome:
            for field in values[PAIRS[0]]:
                compare(
                    "metric_" + field,
                    outcome["metrics"][key][field],
                    fsum(values[d][field] for d in expected) / len(expected),
                    counts,
                    errors,
                )
    if "backups" in plan:
        check_backups(validation, result, single, values, plan, outcome, counts, errors)
    if "risks" in plan:
        for d, value in zip(PAIRS, result[0], strict=True):
            compare("validation_risks", plan["risks"][str(d)], value, counts, errors)
    if "menus" in plan:
        for d in PAIRS:
            expected = [
                [t.numerator, t.denominator, list(ids[:7])] for t, _, ids in locked[d]
            ]
            require(plan["menus"][str(d)] == expected, "different locked menu", d)
            counts["menus"] += 1


def audit(root):
    files = {f"{name}-{fold}.json": (name, fold) for name in DATA for fold in range(5)}
    folders = ("validation", "decisions", "external", "outcomes")
    for folder in folders:
        found = {p.name for p in (root / folder).glob("*.json")}
        require(
            set(files) == found,
            "missing or unexpected files",
            folder,
            found ^ files.keys(),
        )
    counts, errors = Counter(), {}
    digest = sha256()
    plan_sha = sha256((root / "PLAN.md").read_bytes()).hexdigest()
    lock_path = root / "lock.json"
    lock = None
    if lock_path.exists():
        raw = lock_path.read_bytes()
        lock_sha = sha256(raw).hexdigest()
        obj = json.loads(raw, object_pairs_hook=unique_keys)
        lock = obj.get("hashes", obj.get("decisions", obj))
    for name, key in sorted(files.items()):
        docs, hashes = {}, {}
        for folder in folders:
            raw = (root / folder / name).read_bytes()
            hashes[folder] = sha256(raw).hexdigest()
            digest.update(f"{folder}/{name} {hashes[folder]}\n".encode())
            doc = json.loads(raw, object_pairs_hook=unique_keys)
            require((doc["dataset"], doc["fold"]) == key, "file identity", folder, name)
            docs[folder] = doc
            require(
                set(doc["regimes"]) == set(REGIMES), "unexpected regimes", folder, name
            )
        if lock is not None:
            require(lock[name] == hashes["decisions"], "decision hash", name)
            require(
                docs["decisions"]["validation"] == hashes["validation"]
                and docs["decisions"]["plan"] == plan_sha,
                "validation hash",
                name,
            )
            require(
                docs["outcomes"]["decision"] == hashes["decisions"]
                and docs["outcomes"]["external"] == hashes["external"],
                "outcome hash",
                name,
            )
            counts["locked_panels"] += 1
            meta = root / "test_meta" / name
            if meta.exists():
                test = json.loads(meta.read_bytes(), object_pairs_hook=unique_keys)
                require(
                    test["lock_sha256"] == lock_sha
                    and test["external_sha256"] == hashes["external"],
                    "external lock",
                    name,
                )
                counts["linked_external"] += 1
        for regime in REGIMES:
            try:
                val, plan, test, out = (docs[f]["regimes"][regime] for f in folders)
                check_game(table(val), table(test), plan, out, counts, errors)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError((name, regime, str(exc))) from exc
            counts[regime + "_games"] += 1
    return dict(
        verified=True,
        tolerance=EPS,
        counts=dict(counts),
        max_abs_error=errors,
        scope="Paired score tables, deletion and backup choices, per-deletion test losses. "
        "No refits or cohort construction.",
        method="Exact rational intersection of validation winning intervals by budget. "
        "Both limiting payoffs at all switches with direct test maxima.",
        plan_sha256=plan_sha,
        input_manifest_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = json.dumps(audit(args.root), indent=2, sort_keys=True, allow_nan=False)
    (args.root / "audit.json").write_text(summary + "\n", encoding="utf8")
    print(summary)
