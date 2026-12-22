"""Pointwise accounting of worst frozen-menu losses. Reads sealed tables only."""

import csv
import json
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from dispatch_menu import freeze

OUT = Path(__file__).resolve().parents[1] / "analysis/review/decomposition"
SOURCE = OUT.parents[1] / "dispatch"
PLAN = "c42f0219730aee766b348d781190f605930bda98d5b51aa7b10fa4ae1ec8d366"
EVIDENCE = "b2b668ad020590091ce8bce9271f94f381dab29e05ec4b79edd281f52eacb427"
EPS = 1e-12
# At most six groups survive, so the last three budgets have the same winner.
WEIGHTS = (5,) * 6 + (14,)
W = F(sum(WEIGHTS[1:]), 40)
PAIRS = [d for d in range(256) if d.bit_count() == 2]
FEASIBLE = {d: [(s, s.bit_count()) for s in range(256) if not s & d] for d in PAIRS}
METRICS = (
    "policy",
    "attainable",
    "choice",
    "oracle",
    "attainable_min",
    "attainable_max",
    "choice_min",
    "choice_max",
    "left_only",
    "interior",
    "ambiguous",
)


def envelopes(a, b):
    """Evaluate every candidate B with integers sharing a common denominator."""
    values = [F(x) for x in a + b]
    scale = max(v.denominator for v in values)
    raw = [int(v * scale) for v in values]
    assert all(z == x * scale for x, z in zip(values, raw, strict=True))

    @lru_cache(maxsize=None)
    def at(t):
        i, j = t.numerator, t.denominator
        line = [(j - i) * x + i * y for x, y in zip(raw[:256], raw[256:], strict=True)]
        best = {}
        for d, feasible in FEASIBLE.items():
            layer = [0] * 7
            for mask, k in feasible:
                if line[mask] > layer[k]:
                    layer[k] = line[mask]
            for k in range(1, 7):
                layer[k] = max(layer[k - 1], layer[k])
            best[d] = sum(x * w for x, w in zip(layer, WEIGHTS, strict=True))
        return line, best, max(best.values()), 40 * scale * j

    return at


def switches(steps):
    table = {F(i, j): ids for i, j, ids in steps}
    assert len(table) == len(steps) and min(table) == 0 and max(table) < 1
    return table


def sweep(d, menu, test_menu, at):
    """Exact rational witnesses. The test switches refine but never change the menu."""
    validation = switches(menu)
    nodes = sorted(validation.keys() | switches(test_menu).keys() | {F(1)})
    trials = []
    for lo, hi in zip(nodes, nodes[1:]):
        if lo in validation:
            active = validation[lo]
        assert all(s.bit_count() <= j and not s & d for j, s in enumerate(active))
        for t, side in [(lo, "right"), (hi, "left")]:
            line, best, winner, scale = at(t)
            deployed = sum(w * line[s] for w, s in zip(WEIGHTS, active, strict=True))
            a = F(winner - best[d], scale)
            c = F(best[d] - deployed, scale)
            total = F(winner - deployed, scale)
            assert a >= 0 and c >= 0 and a + c == total
            left_only = side == "left" and t < 1 and t in validation
            trials.append((total, t, left_only, side, a, c))
    deployed_max = max(z[0] for z in trials)
    # The boundaries of the original validation menu suffice for the supremum.
    assert max(z[0] for z in trials if z[1] in validation or z[1] == 1) == deployed_max
    worst = [z for z in trials if z[0] == deployed_max]
    # Earliest share, deployed side first. At a test-only knot both limits coincide.
    loss, t, _, side, a, c = min(worst, key=lambda z: (z[1], z[2], z[3] == "left"))
    amin, amax = min(z[4] for z in worst), max(z[4] for z in worst)
    left_only = all(z[2] for z in worst)
    return dict(
        policy=loss,
        attainable=a,
        choice=c,
        oracle=max(z[4] for z in trials),
        attainable_min=amin,
        attainable_max=amax,
        choice_min=loss - amax,
        choice_max=loss - amin,
        left_only=int(left_only),
        interior=int(0 < t < 1),
        ambiguous=int(amin != amax),
        t=float(t),
        numerator=t.numerator,
        denominator=t.denominator,
        side=side,
        candidates=len(trials),
        maximizing_sites=len({(z[1], z[2]) for z in worst}),
    )


def decompose(validation, external, frozen):
    a, b = (validation[k] for k in ("first", "second"))
    x, y = (external[k] for k in ("first", "second"))
    assert freeze(a, b) == frozen
    delta = max(abs(F(i) - F(j)) for i, j in zip(a + b, x + y, strict=True))
    test = freeze(x, y)
    at = envelopes(x, y)
    val_at = envelopes(a, b)
    results = {}
    for d in PAIRS:
        row = sweep(d, frozen[d], test[d], at)
        row["validation"] = sweep(d, frozen[d], frozen[d], val_at)["policy"]
        assert abs(row["validation"] - row["policy"]) <= 2 * W * delta
        results[d] = row
    at.cache_clear()
    val_at.cache_clear()
    return results, delta


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(panels):
    ordered = sorted({(p["regime"], p["method"]) for p in panels})
    assert len(ordered) == 22
    names = sorted({p["dataset"] for p in panels})
    assert len(names) == 10
    tasks = []
    results = {}
    for regime, method in ordered:
        per_task = []
        for dataset in names:
            group = [
                p
                for p in panels
                if (p["regime"], p["method"], p["dataset"]) == (regime, method, dataset)
            ]
            assert sorted(p["fold"] for p in group) == list(range(5))
            row = {k: fmean(p[k] for p in group) for k in METRICS}
            tasks.append(dict(regime=regime, method=method, dataset=dataset, **row))
            per_task.append(list(row.values()))
        results[regime, method] = np.asarray(per_task)
    write_csv("tasks.csv", tasks)
    draws = np.random.default_rng(819228).integers(0, 10, (50000, 10))
    original = {
        (r["regime"], r["method"], r["metric"]): r
        for r in read_csv(SOURCE / "panel_summary.csv")
    }
    summary = []
    contrasts = []
    for regime, method in ordered:
        vals = results[regime, method]
        ref = results[regime, "segment"]
        summary.append(
            dict(
                regime=regime,
                method=method,
                **dict(zip(METRICS, vals.mean(axis=0), strict=True)),
            )
        )
        for j, metric in enumerate(METRICS[:4]):
            diff = ref[:, j] - vals[:, j]
            bs = diff[draws].mean(axis=1)
            a, b, c, d = np.quantile(bs, [0.0125, 0.025, 0.975, 0.9875])
            line = dict(
                regime=regime,
                method=method,
                metric=metric,
                mean=fmean(vals[:, j]),
                diff=fmean(diff),
                se=bs.std(ddof=1),
                lo95=b,
                hi95=c,
                lo975=a,
                hi975=d,
                wins=int(sum(diff < -EPS)),
                ties=int(sum(abs(diff) <= EPS)),
                losses=int(sum(diff > EPS)),
            )
            if metric in ("policy", "oracle"):
                prior = original[regime, method, metric]
                assert all(
                    abs(float(prior[k]) - v) <= EPS for k, v in list(line.items())[3:]
                )
            contrasts.append(line)
    write_csv("summary.csv", summary)
    write_csv("contrasts.csv", contrasts)
    for row in summary:
        if row["method"] in ("segment", "joint", "banzhaf", "robust_banzhaf"):
            print(
                row["regime"],
                row["method"],
                " ".join(f"{row[key] * 1000:.5f}" for key in METRICS[:4]),
            )


def main():
    if (
        not __debug__
        or sha(OUT / "PLAN.md") != PLAN
        or sha(SOURCE / "evidence.json") != EVIDENCE
    ):
        raise RuntimeError("Changed protocol, inputs or execution flags")
    manifest = json.loads((SOURCE / "evidence.json").read_bytes())
    for rel in ("lock.json", "panel_summary.csv"):
        assert sha(SOURCE / rel) == manifest[rel]
    lock = json.loads((SOURCE / "lock.json").read_bytes())
    assert len(lock) == 50
    panels, details, bounds = [], [], []
    errors = dict(policy=0, oracle=0, validation=0)
    for file, digest in lock.items():
        parts = {}
        for folder in ("validation", "decisions", "external", "outcomes"):
            name = f"{folder}/{file}"
            assert sha(SOURCE / name) == manifest[name]
            parts[folder] = json.loads((SOURCE / name).read_bytes())
        assert digest == manifest[f"decisions/{file}"] == parts["outcomes"]["decision"]
        assert parts["outcomes"]["external"] == manifest[f"external/{file}"]
        assert parts["decisions"]["validation"] == manifest[f"validation/{file}"]
        for regime in ("pc", "random"):
            ids = dict(
                regime=regime,
                dataset=parts["decisions"]["dataset"],
                fold=parts["decisions"]["fold"],
            )
            plan = parts["decisions"]["regimes"][regime]
            observed = parts["outcomes"]["regimes"][regime]
            menu = {int(d): v for d, v in plan["menus"].items()}
            rows, delta = decompose(
                parts["validation"]["regimes"][regime],
                parts["external"]["regimes"][regime],
                menu,
            )
            for d, row in rows.items():
                for key in errors:
                    diff = abs(row[key] - observed["by_mask"][str(d)][key])
                    errors[key] = max(diff, errors[key])
                    assert diff <= EPS
                details.append(
                    dict(
                        **ids,
                        mask=d,
                        **{
                            k: float(v) if isinstance(v, F) else v
                            for k, v in row.items()
                        },
                    )
                )
            vstar = min(r["validation"] for r in rows.values())
            lstar = min(r["policy"] for r in rows.values())
            exact = [d for d in PAIRS if rows[d]["validation"] == vstar]
            locked = plan["chosen"]["segment"]
            extra = max(rows[d]["policy"] - lstar for d in exact)
            slack = max(rows[d]["validation"] - vstar for d in locked)
            deployed = max(rows[d]["policy"] - lstar for d in locked)
            assert extra <= 4 * W * delta and deployed <= 4 * W * delta + slack
            bounds.append(
                dict(
                    **ids,
                    delta=float(delta),
                    bound=float(4 * W * delta),
                    max_fixed_difference=float(
                        max(abs(r["validation"] - r["policy"]) for r in rows.values())
                    ),
                    exact_excess=float(extra),
                    max_tie_slack=float(slack),
                    locked_excess=float(deployed),
                    exact_count=len(exact),
                    selected_count=len(locked),
                )
            )
            assert len(plan["chosen"]) == 11
            for method, chosen in plan["chosen"].items():
                row = {key: fmean(rows[d][key] for d in chosen) for key in METRICS}
                assert abs(row["attainable"] + row["choice"] - row["policy"]) < EPS
                assert all(
                    abs(row[k] - observed["metrics"][method][k]) < EPS
                    for k in ("policy", "oracle")
                )
                panels.append(dict(**ids, method=method, **row))
    assert len(details) == 2800 and len(panels) == 1100 and len(bounds) == 100
    write_csv("witnesses.csv", details)
    write_csv("panels.csv", panels)
    write_csv("bounds.csv", bounds)
    summarize(panels)
    audit = dict(
        plan=PLAN,
        dispatch=EVIDENCE,
        source=sha(Path(__file__)),
        test_source=sha(Path(__file__).with_name("test_review_decomposition.py")),
        max_abs_errors=errors,
        actions=len(details),
        panels=len(bounds),
        exact_candidate_checks=sum(r["candidates"] for r in details),
        component_ranges_nonzero=sum(r["ambiguous"] for r in details),
        outputs={p.name: sha(p) for p in sorted(OUT.glob("*.csv"))},
    )
    (OUT / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    print(audit)


if __name__ == "__main__":
    main()
