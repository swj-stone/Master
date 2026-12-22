"""Timing for the locked eight-group experiment, plus metadata checks."""

from random import Random
from statistics import median
from time import perf_counter_ns

from threadpoolctl import threadpool_limits
import numpy as np

from cohort_bound import bounds
from cohort_study import ROOT, PLAN_HASH, read, digest, tables, export
from commitment import profile
from segment import solve_segment, _layout, EPS


def direct(x):
    actions, masks, starts, weights = _layout(8, 2)
    values = np.maximum.reduceat(x[:, masks], starts, axis=2)
    phi = (np.maximum.accumulate(values, axis=2) * weights).sum(axis=2)
    risk = (phi.max(axis=1, keepdims=True) - phi).max(axis=0)
    return [actions[i] for i in np.flatnonzero(risk <= risk.min() + EPS)]


def timed(t, saved, rng):
    a, b = t
    x = np.array(t)
    risks = {int(k): v for k, v in saved["risks"].items()}
    routines = {
        "segment": (lambda: solve_segment(a, b), 3),
        "endpoints": (lambda: direct(x), 32),
        "bound": (lambda: bounds(a, b), 16),
        "profile": (lambda: profile(risks, 8, 2), 32),
    }
    assert direct(x) == saved["chosen"]["two_views"]
    assert solve_segment(a, b)["selected"] == saved["chosen"]["segment"]
    times = {method: [] for method in routines}
    for fn, _ in routines.values():
        fn()
    order = list(routines)
    for _ in range(5):
        rng.shuffle(order)
        for method in order:
            fn, count = routines[method]
            start = perf_counter_ns()
            for _ in range(count):
                fn()
            times[method].append((perf_counter_ns() - start) / count / 1e6)
    return {k + "_ms": median(v) for k, v in times.items()}


def run():
    rng = Random(741927)
    rows = []
    for name, h in read(ROOT / "decisions.json").items():
        meta = read(ROOT / "meta" / name)
        assert (
            digest(ROOT / "decisions" / name) == h and meta["plan_sha256"] == PLAN_HASH
        )
        for key in ("validation", "external"):
            assert digest(ROOT / key / name) == meta["table_sha256"][key]
        groups = meta["groups"]
        assert (
            len(groups) == 8
            and len(set(sum(groups, [])))
            == sum(map(len, groups))
            == meta["varying_features"]
        )
        assert sum(meta["ridge"].values()) == 255
        p = read(ROOT / "decisions" / name)["regimes"]["hard"]
        data = read(ROOT / "validation" / name)["regimes"]["hard"]
        checks = meta["checks"]
        cohort = meta["score_metadata"]["external"]["hard"]
        rows.append(
            dict(
                dataset=meta["dataset"],
                fold=meta["fold"],
                raw=meta["raw_features"],
                varying=meta["varying_features"],
                min_group=min(map(len, groups)),
                max_group=max(map(len, groups)),
                n_low=cohort["first"]["n"],
                n_high=cohort["second"]["n"],
                checks=len(checks),
                err=max(c["max_abs_error"] for c in checks),
                table_ms=1000 * meta["timing"]["without_reference_s"],
                **timed(tables(data), p, rng),
            )
        )
    assert len(rows) == 50
    export("timing.csv", rows)
    print(
        "Reference fits",
        sum(r["checks"] for r in rows),
        "max error",
        max(r["err"] for r in rows),
    )
    for key in rows[0]:
        if key.endswith("_ms"):
            values = [r[key] for r in rows]
            print(key, median(values), min(values), max(values))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
