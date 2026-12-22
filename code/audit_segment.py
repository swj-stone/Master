"""Verify segment plans by intersecting linear inequalities for each mask.

All imported helpers are independent verifiers. No optimizer, simulation
generator, selection or reporting code used in the study is imported.
"""

import json
import math
from statistics import fmean, stdev

import numpy as np

from audit_regret import (
    COUNTS,
    ERROR,
    OUT,
    PAIRS,
    ROOT,
    TOL,
    WEIGHTS,
    check_risk,
    compare,
    digest,
    ensure,
    group,
    load_csv,
    mean,
    outcomes,
    policies,
    selected,
)


FEASIBLE = np.array([[m for m in range(256) if not d & m] for d in PAIRS])
SIZE = np.array([m.bit_count() for m in range(256)])[FEASIBLE]
CHEAPER = SIZE[:, :, None] >= SIZE[:, None, :]
LAYERS = [
    np.stack([row[size <= j] for row, size in zip(FEASIBLE, SIZE)]) for j in range(9)
]


def independent_segment(x, y, saved):
    """At a genuine crossing the larger of the two tied masks is optimal
    at its own budget. Its interval of optimality at that budget ends or
    begins at the crossing. Intersect all inequalities at the mask's own
    budget. Include every resulting endpoint for every action.
    """
    a, b = x[FEASIBLE], y[FEASIBLE]
    left = a[:, :, None] - a[:, None, :]
    right = b[:, :, None] - b[:, None, :]
    # If both endpoints lose, this line cannot win. Otherwise each
    # strict endpoint loss imposes a lower or upper limit on t.
    alive = ~(CHEAPER & (left < 0) & (right < 0)).any(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = left / (left - right)
    low = np.where(CHEAPER & (left < 0) & (right >= 0), t, 0).max(axis=2)
    high = np.where(CHEAPER & (right < 0) & (left >= 0), t, 1).min(axis=2)
    possible = alive & (low <= high + 1e-14)
    endpoints = np.unique(np.r_[0.0, low[possible], high[possible], 1.0])

    def regret(times):
        scores = x[:, None] + (y - x)[:, None] * times
        integrated = sum(
            weight * scores[masks].max(axis=1)
            for masks, weight in zip(LAYERS, WEIGHTS, strict=True)
        )
        return integrated.max(axis=0) - integrated

    exact = regret(endpoints).max(axis=1)
    witness = np.array([saved["witnesses"][str(d)] for d in PAIRS])
    ensure(np.all((0 <= witness) & (witness <= 1)), "witness outside segment")
    attained = regret(witness).diagonal()
    for d, actual, reported in zip(PAIRS, exact, attained, strict=True):
        compare("segment_risks", saved["risks"][str(d)], actual, d)
        compare("segment_witnesses", reported, actual, d)
    compare("segment_optima", saved["value"], min(exact))
    risks = dict(zip(PAIRS, exact, strict=True))
    ensure(saved["selected"] == selected(risks), "segment choice")
    COUNTS["endpoint_evaluations"] += len(endpoints)
    return risks


def reproduce(seed, design, data):
    """Independent reconstruction of all 256 fits via augmented least squares."""
    rng, fit, a, b = np.random.default_rng(seed).spawn(4)
    original = rng.permutation(8)
    beta = np.array([1.0, 0, 0.75, 0, 0.5, 0, 0.25, 0])[original]
    rho = 0.95 if design == "substitutes" else 0.0
    same_feature = original[:, None] == original[None, :]
    pair = original[:, None] // 2 == original[None, :] // 2
    cov = np.where(same_feature, 1.0, np.where(pair, rho, 0.0))
    ensure(
        np.array_equal(cov, data["cov"]) and np.array_equal(beta, data["beta"]),
        design,
        seed,
    )
    factor = np.linalg.cholesky(cov)

    def draw(generator, n):
        features = generator.normal(size=(n, 8)) @ factor.T
        return features, features @ beta + generator.normal(size=n)

    X, target = draw(fit, 128)
    A, ar = draw(a, 64)
    B, br = draw(b, 64)
    augmented = np.vstack([X, np.eye(8)])
    response = np.r_[target, np.zeros(8)]
    weights = np.zeros((8, 256))
    for mask in range(1, 256):
        cols = [i for i in range(8) if mask & (1 << i)]
        weights[cols, mask] = np.linalg.lstsq(augmented[:, cols], response, rcond=None)[
            0
        ]
    err_a = ((A @ weights - ar[:, None]) ** 2).mean(axis=0)
    err_b = ((B @ weights - br[:, None]) ** 2).mean(axis=0)
    noise_plus_bias = 1 + ((factor.T @ (weights - beta[:, None])) ** 2).sum(axis=0)
    compare("variance", data["var_y"], 2.875)
    for field, values in (
        ("first", 1 - err_a / 2.875),
        ("second", 1 - err_b / 2.875),
        ("population", 1 - noise_plus_bias / 2.875),
        ("mse", (err_a + err_b) / 2),
    ):
        compare(
            "fresh_" + field + "_max", np.max(np.abs(values - data[field])), 0, seed
        )
    COUNTS["fresh_masks"] += 256


def replay():
    lock = json.loads((OUT / "segment_lock.json").read_bytes())
    initial = json.loads((OUT / "lock.json").read_bytes())
    fresh = {
        f"{'independent' if seed < 742300 else 'substitutes'}-{seed}.json"
        for seed in range(742100, 742500)
    }
    ensure(set(lock) == set(initial["plans"]) | fresh and len(lock) == 650, "lock")
    order_path = ROOT / "all_metrics" / "orders.json"
    ensure(digest(order_path) == initial["orders"], "ordering hash")
    ranks = {(r["dataset"], r["fold"]): r for r in json.loads(order_path.read_bytes())}
    predictions = load_csv(
        ROOT / "all_metrics" / "predictions.csv", ("dataset", "fold", "pair")
    )
    results = {}
    for filename, sha in sorted(lock.items()):
        path = OUT / "segment_plans" / filename
        ensure(sha == digest(path), filename, "hash")
        plan = json.loads(path.read_bytes())
        source = OUT / plan["source"] / filename
        ensure(plan["validation_sha256"] == digest(source), filename, "validation hash")
        val = json.loads(source.read_bytes())
        name, fold = val["dataset"], val["fold"]
        ensure(
            filename == f"{name}-{fold}.json"
            and plan["dataset"] == name
            and plan["fold"] == fold,
            filename,
        )
        new = filename in fresh
        real = plan["source"] == "real"
        ensure(
            new == (plan["source"] == "fresh") and real == ((name, fold) in ranks),
            filename,
        )
        base = OUT / ("fresh_base" if new else "plans") / filename
        if not new:
            ensure(digest(base) == initial["plans"][filename], filename, "base hash")
        original = json.loads(base.read_bytes())
        ensure(
            all(plan[k] == v for k, v in original.items() if k != "chosen"),
            filename,
            "base values",
        )
        ensure(
            all(plan["chosen"][m] == ds for m, ds in original["chosen"].items()),
            filename,
            "base actions",
        )
        x, y = np.clip([val["first"], val["second"]], 0, 1)
        segment = independent_segment(x, y, plan["segment"])
        center = ((x + y) / 2).tolist()
        low, high = np.minimum(x, y), np.maximum(x, y)
        risks, bounds = check_risk(plan, low, high)
        ensure(
            all(segment[d] <= risks[d] + TOL for d in PAIRS), filename, "box dominance"
        )
        choices = policies(val, ranks.get((name, fold)), center, risks, bounds)
        choices["segment"] = selected(segment)
        ensure(
            choices == {m: sorted(ds) for m, ds in plan["chosen"].items()},
            filename,
            "choices",
        )
        if real:
            ext = json.loads(
                (ROOT / "index" / name / str(fold) / "outcomes.json").read_bytes()
            )
            ensure(ext["plan_sha256"] == val["plan_sha256"], filename)
            truth = [ext["test"][str(s)] for s in range(256)]
        else:
            ext = json.loads((OUT / "simulation" / filename).read_bytes())
            ensure(
                all(ext[k] == v for k, v in val.items()),
                filename,
                "simulated validation",
            )
            if new:
                reproduce(fold, name, ext)
            truth = ext["population"]
        rows = outcomes(
            val,
            filename,
            truth,
            risks,
            bounds,
            center,
            low,
            high,
            predictions if real else None,
        )
        for d in PAIRS:
            rows[d]["segment_risk"] = segment[d]
        for method, ds in choices.items():
            row = mean([rows[d] for d in ds])
            row.update(
                ties=len(ds),
                changed=ds != choices["segment"],
                inferior=row["segment_risk"] > min(segment.values()) + TOL,
            )
            key = (
                "fresh" if new else "initial",
                "real" if real else name,
                name,
                str(fold),
                method,
            )
            results[key] = row
        COUNTS["fresh_plans" if new else "initial_plans"] += 1
        COUNTS["fresh_choices" if new else "initial_choices"] += len(choices)
    return results


def contrasts(rows):
    checks = {}
    for design in ("independent", "substitutes"):
        subset = {
            (int(f), m): r
            for (batch, study, _, f, m), r in rows.items()
            if batch == "fresh" and study == design
        }
        methods = {m for f, m in subset}
        seeds = sorted({f for f, m in subset})
        ensure(len(seeds) == 200 and len(methods) == 23, design)
        for m in methods:
            for field in ("regret", "segment_risk", "hv", "igd_plus", "r2"):
                baseline = [subset[f, m][field] for f in seeds]
                diff = [
                    subset[f, "segment"][field] - subset[f, m][field] for f in seeds
                ]
                signed = [-v if field in ("hv", "r2") else v for v in diff]
                values = sorted(baseline)
                checks[design, field, m] = dict(
                    delta=fmean(diff),
                    se=stdev(map(float, diff)) / math.sqrt(200),
                    q90=0.9 * values[179] + 0.1 * values[180],
                    wins=sum(v < -TOL for v in signed),
                    ties=sum(abs(v) <= TOL for v in signed),
                    losses=sum(v > TOL for v in signed),
                )
    return checks


def check_csv(stem, keys, expected):
    obs = load_csv(OUT / f"segment_{stem}.csv", keys)
    ensure(set(obs) == set(expected), stem, "row keys")
    for key, row in expected.items():
        ensure(set(obs[key]) == set(row), stem, key, set(obs[key]) ^ set(row))
        for field, v in row.items():
            compare(stem, obs[key][field], v, key, field)
            if stem == "folds" and field in (
                "regret",
                "segment_risk",
                "hv",
                "igd_plus",
                "r2",
            ):
                compare("fold_" + field, obs[key][field], v, key)
    COUNTS[stem + "_rows"] = len(obs)


def main():
    rows = replay()
    check_csv("folds", ("batch", "study", "dataset", "fold", "method"), rows)
    tasks = group(rows, 3)
    check_csv("tasks", ("batch", "study", "dataset", "method"), tasks)
    macro = group(tasks, 2)
    for key, row in macro.items():
        if key[1] == "real":
            row.pop("rmse")
            row.pop("mae")
    check_csv("macro", ("batch", "study", "method"), macro)
    comparisons = contrasts(rows)
    check_csv("contrasts", ("study", "metric", "other"), comparisons)
    overview = {}
    for design in ("independent", "substitutes"):
        overview[design] = {
            m: dict(
                population_regret=macro["fresh", design, m]["regret"],
                **{k: float(v) for k, v in comparisons[design, "regret", m].items()},
            )
            for m in ["segment", "coupled", "two_views", "joint", "minpi"]
        }
    details = dict(
        verified=True,
        tolerance=TOL,
        counts=COUNTS,
        max_abs_error=ERROR,
        method="Intersected pairwise affine inequalities for all masks at their own size. Evaluated every deletion at all boundaries and endpoints.",
        scope="All segment decisions and outcomes replayed. Each fresh simulated score was independently rechecked via augmented least squares from its seed. Real prediction metrics and fit-only rankings were reused.",
        fresh_segment_minus_comparator=overview,
        sha256={
            p: digest(OUT / p)
            for p in [
                "segment_lock.json",
                "segment_folds.csv",
                "segment_tasks.csv",
                "segment_macro.csv",
                "segment_contrasts.csv",
            ]
        },
    )
    (OUT / "segment_audit.json").write_text(
        json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(COUNTS)
    print(ERROR)
    print(overview)


if __name__ == "__main__":
    main()
