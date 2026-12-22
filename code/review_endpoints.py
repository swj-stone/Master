"""Theorem 4 audit on both frozen fixed-cutpoint validation regimes.

The check reads no test outcomes. Timings are a separate optional run.
"""

import argparse
import csv
import json
import platform
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, median
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from cohort_audit import segment as intersect
from cohort_bound import bounds
from cohort_study import PAIRS, audit_interiors, digest, read, tables, winners
from cohort_time import direct
from commitment import profile
from dispatch_study import PLAN_HASH, REGIMES, ROOT
from segment import EPS, solve_segment
from test_cohort_bound import reference

OUT = ROOT.parent / "review" / "endpoints"
REVIEW = "6d52cff587547433306afe58ee30c430d60261ba64135891dc61279f2a0b91c6"
LOCK = "c8055eb381e429dc38aa875c528d760f0a3e40c6c0ada9a870b3a8efa37857d7"
SEED = 741927


def panels():
    assert digest(OUT / "PLAN.md") == REVIEW
    assert digest(ROOT / "PLAN.md") == PLAN_HASH and digest(ROOT / "lock.json") == LOCK
    locked = read(ROOT / "lock.json")
    assert len(locked) == 50
    result = []
    for name, sha in sorted(locked.items()):
        decision = ROOT / "decisions" / name
        assert digest(decision) == sha
        record = read(decision)
        path = ROOT / "validation" / name
        assert record["validation"] == digest(path) and record["plan"] == PLAN_HASH
        source = read(path)
        assert all(source[key] == record[key] for key in ("dataset", "fold"))
        for regime in REGIMES:
            data = source["regimes"][regime]
            x = np.asarray(tables(data))
            assert (x == [data["first"], data["second"]]).all()
            key = dict(dataset=record["dataset"], fold=record["fold"], regime=regime)
            result.append((key, x, record["regimes"][regime]))
    assert len({k["dataset"] for k, _, _ in result}) == 10
    for name in {k["dataset"] for k, _, _ in result}:
        for g in REGIMES:
            assert sorted(
                k["fold"]
                for k, _, _ in result
                if k["dataset"] == name and k["regime"] == g
            ) == list(range(5))
    return result


def certify(limits):
    """All endpoint choices must be minimizers to within the numerical tolerance."""
    e = {d: lower for d, (lower, _) in limits.items()}
    picks = winners(e)
    passed = all(limits[d][1] <= min(e[c] for c in e if c != d) + EPS for d in picks)
    return picks, passed


def fallback(x):
    picks, passed = certify(bounds(*x))
    return picks if passed else solve_segment(*x)["selected"]


def audit_panel(key, x, saved):
    a, b = x
    exact = solve_segment(a, b)
    risk = exact["risks"]
    limits = bounds(a, b)
    ep, passed = certify(limits)
    seg = exact["selected"]
    assert ep == direct(x) == saved["chosen"]["two_views"]
    assert seg == saved["chosen"]["segment"]
    assert fallback(x) == (ep if passed else seg)
    best_e = min(v[0] for v in limits.values())
    best_r = min(risk.values())
    # Exclude every outsider using its lower bound and the smallest upper bound.
    cutoff = min(v[1] for v in limits.values()) + EPS
    complete = passed and all(limits[c][0] > cutoff for c in PAIRS if c not in ep)
    assert not passed or set(ep) <= set(seg)
    assert not complete or ep == seg

    # Two independent paths: direct switch evaluation for E,U, and
    # intersection of linear feasibility constraints for R and E.
    ref = reference(a.tolist(), b.tolist(), 8, 2)
    rr, ee, _, _ = intersect(x, tuple(PAIRS))
    rows = []
    for i, d in enumerate(PAIRS):
        lower, upper = limits[d]
        err = max(
            abs(risk[d] - saved["risks"][str(d)]),
            abs(lower - ref[d][0]),
            abs(upper - ref[d][1]),
            abs(risk[d] - rr[i]),
            abs(lower - ee[i]),
        )
        assert err <= EPS and lower - EPS <= risk[d] <= upper + EPS
        if risk[d] > lower + EPS:
            assert 0 < exact["witnesses"][d] < 1
        rows.append(
            dict(
                **key,
                mask=d,
                endpoint=lower,
                upper=upper,
                segment=risk[d],
                witness=exact["witnesses"][d],
                interior=int(risk[d] > lower + EPS),
                endpoint_choice=int(d in ep),
                segment_choice=int(d in seg),
                excess=risk[d] - best_r,
                bound=upper - best_e,
                check_error=float(err),
            )
        )
    picked = [r for r in rows if r["endpoint_choice"]]
    count = sum(r["interior"] for r in rows)
    cap = fmean(r["bound"] for r in picked)
    extra = fmean(r["excess"] for r in picked)
    old = audit_interiors(a, b, exact)
    assert old["interior"] == count and old["certified"] == passed
    assert abs(old["excess"] - extra) <= EPS and abs(old["certificate"] - cap) <= EPS
    assert -EPS <= extra <= cap + EPS
    report = dict(
        **key,
        interior=count,
        any_interior=int(count > 0),
        ep_ties=int(len(ep) > 1),
        seg_ties=int(len(seg) > 1),
        changed=int(ep != seg),
        optimal=int(set(ep) <= set(seg)),
        certified=int(passed),
        complete=int(complete),
        bound=cap,
        excess=extra,
        positive=int(extra > EPS),
        max_check=max(r["check_error"] for r in rows),
    )
    return report, rows


def summarize(reports):
    out = []
    for regime in REGIMES:
        dataset = [r for r in reports if r["regime"] == regime]
        totals = {
            k: sum(r[k] for r in dataset)
            for k in (
                "interior",
                "any_interior",
                "ep_ties",
                "seg_ties",
                "changed",
                "optimal",
                "certified",
                "complete",
                "positive",
            )
        }
        agg = {
            fn + "_" + k: op(r[k] for r in dataset)
            for fn, op in (("mean", fmean), ("max", max))
            for k in ("bound", "excess")
        }
        out.append(
            dict(
                regime=regime,
                panels=len(dataset),
                pairs=len(PAIRS) * len(dataset),
                **totals,
                **agg,
                max_check=max(r["max_check"] for r in dataset),
            )
        )
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(data, out):
    reports, pairs = [], []
    for key, x, saved in data:
        report, rows = audit_panel(key, x, saved)
        reports.append(report)
        pairs.extend(rows)
    summary = summarize(reports)
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "panels.csv", reports)
    write_csv(out / "summary.csv", summary)
    print(json.dumps(summary, indent=2))


def batches(x, saved, rng):
    a, b = x
    risks = {int(k): value for k, value in saved["risks"].items()}
    routines = {
        "endpoints": (lambda: direct(x), 32),
        "bound": (lambda: bounds(a, b), 16),
        "segment": (lambda: solve_segment(a, b), 3),
        "fallback": (lambda: fallback(x), 3),
        "profile": (lambda: profile(risks, 8, 2), 32),
    }
    for name, (fn, _) in routines.items():
        warmup = fn()
        if name == "endpoints":
            assert warmup == saved["chosen"]["two_views"]
        elif name == "segment":
            assert warmup["selected"] == saved["chosen"]["segment"]
        elif name == "fallback":
            assert set(warmup) <= set(saved["chosen"]["segment"])
    order = list(routines)
    for batch in range(5):
        rng.shuffle(order)
        for idx, name in enumerate(order):
            fn, reps = routines[name]
            start = perf_counter_ns()
            for _ in range(reps):
                fn()
            elapsed = perf_counter_ns() - start
            yield dict(
                batch=batch,
                position=idx,
                method=name,
                reps=reps,
                elapsed_ns=elapsed,
                mean_ms=elapsed / reps / 1e6,
            )


def timing_summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["regime"], r["method"], r["dataset"], r["fold"]].append(
            float(r["mean_ms"])
        )
    result = []
    for (g, m, d, f), v in grouped.items():
        assert len(v) == 5
        result.append(dict(regime=g, method=m, dataset=d, fold=f, median_ms=median(v)))
    summary = []
    for g in REGIMES:
        for m in sorted({r["method"] for r in result}):
            times = [
                r["median_ms"] for r in result if r["regime"] == g and r["method"] == m
            ]
            assert len(times) == 50
            summary.append(
                dict(
                    regime=g,
                    method=m,
                    median_ms=median(times),
                    min_ms=min(times),
                    max_ms=max(times),
                )
            )
    return result, summary


def timing(data, out):
    rng = Random(SEED)
    rng.shuffle(data)
    raw = []
    for index, (key, x, saved) in enumerate(data):
        raw.extend(dict(panel=index, **key, **r) for r in batches(x, saved, rng))
    result, summary = timing_summary(raw)
    write_csv(out / "timing_batches.csv", raw)
    write_csv(out / "timing_panels.csv", result)
    write_csv(out / "timing_summary.csv", summary)
    meta = dict(
        seed=SEED,
        python=platform.python_version(),
        numpy=np.__version__,
        system=platform.platform(),
        numerical_threads=1,
        plan=REVIEW,
        lock=LOCK,
    )
    (out / "timing_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "timing"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        (timing if args.stage == "timing" else audit)(panels(), args.out)
