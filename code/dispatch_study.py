"""Lock validation menus and decisions, then evaluate the frozen procedures."""

import argparse
import csv
import json
from math import fsum
from statistics import fmean
from pathlib import Path

import numpy as np
from cohort_study import (
    BITS,
    EPS,
    N,
    PAIRS,
    choose,
    digest,
    fixed_risks,
    read,
    mix,
    tables,
    winners,
    write,
)
from commitment import profile
from dispatch_menu import freeze, evaluate
from segment import solve_segment


ROOT = Path(__file__).resolve().parents[1] / "analysis" / "dispatch"
OLD = ROOT.parent / "cohorts"
REGIMES = ("pc", "random")
PREVIOUS = ("soft", "hard", "iid")
PLAN_HASH = "d5e051513c6479ed9b9a1a287a218f8c79c845a2de74ea2ac2b9951542d2f653"
PRIMARY = (
    "segment",
    "joint",
    "banzhaf",
    "two_views",
    "coupled",
    "minpi",
    "min_delta",
    "shapley",
    "robust_banzhaf",
    "single",
    "uniform",
)
BACKUPS = ("p1", "p0", "mean", "single", "banzhaf", "center", "uniform")


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def banzhaf(a):
    return [
        fsum(a[m | bit] - a[m] for m in range(256) if not m & bit) / 128 for bit in BITS
    ]


def robust_banzhaf(a, b):
    excess = []
    for x in (a, b):
        v = banzhaf(x)
        scores = {d: fsum(v[i] for i, bit in enumerate(BITS) if bit & d) for d in PAIRS}
        best = min(scores.values())
        excess.append({d: s - best for d, s in scores.items()})
    return winners({d: max(e[d] for e in excess) for d in PAIRS})


def costs(risks):
    best = [min(x for d, x in risks.items() if d & b) for b in BITS]
    p0 = [value - min(best) for value in best]
    losses = [
        [risks[b | h] - best[j] for j, h in enumerate(BITS) if b != h] for b in BITS
    ]
    return dict(p1=list(map(max, losses)), p0=p0, mean=list(map(fmean, losses)))


def backups(a, b, risks, singleton):
    scores = costs(risks)
    computed = profile(risks, N, 2)["power"]
    assert np.allclose(
        computed, -np.array([scores["p0"], scores["p1"]]), atol=EPS, rtol=0
    )
    midpoint = mix(a, b, 0.5)
    scores.update(
        single=[singleton[m] for m in BITS],
        banzhaf=banzhaf(midpoint),
        center=costs(fixed_risks(midpoint))["p1"],
        uniform=[0.0] * 8,
    )
    return {method: winners(dict(enumerate(row))) for method, row in scores.items()}


def decide(source, old_plan=None):
    a, b = tables(source)
    # The retrospective tables retain raw scores to reproduce the former rankings.
    result = choose(source)
    if old_plan is not None:
        assert result["chosen"] == old_plan["chosen"]
    else:
        assert source["first"] == a and source["second"] == b
    menus = freeze(a, b)
    measures = evaluate(menus, a, b)
    assert max(abs(measures[d]["policy"] - result["risks"][d]) for d in PAIRS) < EPS
    result["chosen"].update(robust_banzhaf=robust_banzhaf(a, b), uniform=PAIRS)
    assert set(result["chosen"]) == set(PRIMARY)
    return dict(
        chosen=result["chosen"],
        risks=result["risks"],
        menus=menus,
        backups=backups(a, b, result["risks"], result["singleton"]),
    )


def ensure_choice(path, record):
    """A score-level replay may verify an earlier choice but must never replace it."""
    if path.exists():
        raw = (json.dumps(record, allow_nan=False, sort_keys=True) + "\n").encode()
        if raw != path.read_bytes():
            raise ValueError(f"replay differs from locked choice: {path}")
        return digest(path)
    if (ROOT / "evidence.json").exists():
        raise FileNotFoundError(path)
    return write(path, record)


def lock():
    from bench_data import DATASETS

    names = sorted(f"{d}-{f}.json" for d in DATASETS for f in range(5))
    for source, regimes, folder, key in [
        (OLD, PREVIOUS, "reference", "reference_lock.json"),
        (ROOT, REGIMES, "decisions", "lock.json"),
    ]:
        records = {}
        for name in names:
            path = source / "validation" / name
            raw = read(path)
            base = read(OLD / "decisions" / name)["regimes"] if source == OLD else {}
            game = {g: decide(raw["regimes"][g], base.get(g)) for g in regimes}
            record = dict(
                dataset=raw["dataset"],
                fold=raw["fold"],
                regimes=game,
                validation=digest(path),
                plan=PLAN_HASH,
                menu_code=digest(Path(__file__).with_name("dispatch_menu.py")),
            )
            records[name] = ensure_choice(ROOT / folder / name, record)
        print(key, ensure_choice(ROOT / key, records), len(records), flush=True)


def external(plan, va, test):
    a, b = tables(va)
    x, y = tables(test)
    by_mask = evaluate(plan["menus"], x, y)
    oracle = solve_segment(x, y)["risks"]
    trained = {int(d): r for d, r in plan["risks"].items()}
    delta = max(abs(q - z) for q, z in zip(a + b, x + y))
    bound = 2 * delta * (7 / 8 + 0.1)
    for d, row in by_mask.items():
        assert oracle[d] <= min(row["fixed"], row["policy"]) + EPS
        assert row["policy"] <= trained[d] + bound + EPS
        row.update(oracle=oracle[d], validation=trained[d])
    metrics = {}
    for rule, ds in plan["chosen"].items():
        metrics[rule] = {
            key: fmean(by_mask[d][key] for d in ds)
            for key in (
                "policy",
                "fixed",
                "mid",
                "oracle",
                "validation",
                "start",
                "end",
            )
        }
    nom = {k: {} for k in BACKUPS}
    valcost = costs(trained)["p1"]
    stability = {}
    for key in ("policy", "oracle", "fixed"):
        risks = {d: by_mask[d][key] for d in PAIRS}
        err = [risks[d] - trained[d] for d in PAIRS]
        span = max(err) - min(err)
        cs = costs(risks)["p1"]
        mae = fmean(abs(i - j) for i, j in zip(cs, valcost))
        assert max(abs(i - j) for i, j in zip(cs, valcost)) <= span + EPS
        for rule, choices in plan["backups"].items():
            nom[rule][key] = fmean(cs[i] for i in choices)
        assert nom["p1"][key] - min(cs) <= 2 * span + 2 * EPS
        stability[key] = dict(oscillation=span, mae=mae, optimum=min(cs), costs=cs)
    return dict(
        by_mask=by_mask, metrics=metrics, backup=nom, stability=stability, delta=delta
    )


def report():
    panels, backups, checks = [], [], []
    for source, regimes, path, key, out in [
        (ROOT, REGIMES, "decisions", "lock.json", "outcomes"),
        (OLD, PREVIOUS, "reference", "reference_lock.json", "reference_outcomes"),
    ]:
        hashes = read(ROOT / key)
        assert len(hashes) == 50
        for file, h in hashes.items():
            assert digest(ROOT / path / file) == h
            plan = read(ROOT / path / file)
            assert plan["menu_code"] == digest(
                Path(__file__).with_name("dispatch_menu.py")
            )
            assert digest(source / "validation" / file) == plan["validation"]
            val = read(source / "validation" / file)
            test = read(source / "external" / file)
            keys = dict(dataset=plan["dataset"], fold=plan["fold"])
            assert all(test[k] == val[k] == v for k, v in keys.items())
            results = {}
            for g in regimes:
                inputs = dict(**keys, regime=g)
                action = plan["regimes"][g]
                r = external(action, val["regimes"][g], test["regimes"][g])
                results[g] = r
                panels.extend(
                    dict(**inputs, method=m, **r["metrics"][m]) for m in PRIMARY
                )
                backups.extend(
                    dict(**inputs, method=m, **r["backup"][m]) for m in BACKUPS
                )
                checks.append(
                    dict(
                        **inputs,
                        delta=r["delta"],
                        **{
                            k: v
                            for k, v in r["stability"]["policy"].items()
                            if k != "costs"
                        },
                    )
                )
            write(
                ROOT / out / file,
                dict(
                    **keys,
                    decision=h,
                    external=digest(source / "external" / file),
                    regimes=results,
                ),
            )
    save("panels.csv", panels)
    save("backups.csv", backups)
    save("checks.csv", checks)
    summarize(panels, PRIMARY, "panel")
    summarize(backups, BACKUPS, "backup")
    print("Replayed", len(panels), "panel and", len(backups), "backup decisions")


def summarize(rows, methods, prefix):
    draws = np.random.default_rng(819228).integers(0, 10, (50000, 10))
    tasks = sorted({row["dataset"] for row in rows})
    assert len(tasks) == 10
    taskrows, summary = [], []
    for g in REGIMES + PREVIOUS:
        for d in tasks:
            for m in methods:
                block = [
                    r
                    for r in rows
                    if (r["dataset"], r["regime"], r["method"]) == (d, g, m)
                ]
                assert len(block) == 5
                taskrows.append(
                    dict(
                        dataset=d,
                        regime=g,
                        method=m,
                        **{k: fmean(x[k] for x in block) for k in list(rows[0])[4:]},
                    )
                )
        by = {
            method: [
                row
                for row in taskrows
                if row["method"] == method and row["regime"] == g
            ]
            for method in methods
        }
        for m in methods:
            for metric in list(rows[0])[4:]:
                x = np.array([r[metric] for r in by[m]])
                ref = np.array([r[metric] for r in by[methods[0]]])
                diff = ref - x
                boot = diff[draws].mean(axis=1)
                lb, lo, hi, ub = np.quantile(boot, [0.0125, 0.025, 0.975, 0.9875])
                reg = np.array([d in ("diabetes", "abalone") for d in tasks])
                summary.append(
                    dict(
                        regime=g,
                        metric=metric,
                        method=m,
                        mean=fmean(x),
                        median=np.median(x),
                        diff=fmean(diff),
                        se=boot.std(ddof=1),
                        lo95=lo,
                        hi95=hi,
                        lo975=lb,
                        hi975=ub,
                        wins=sum(diff < -EPS),
                        ties=sum(abs(diff) <= EPS),
                        losses=sum(diff > EPS),
                        classification=fmean(x[~reg]),
                        regression=fmean(x[reg]),
                        class_diff=fmean(diff[~reg]),
                        reg_diff=fmean(diff[reg]),
                    )
                )
    save(prefix + "_tasks.csv", taskrows)
    save(prefix + "_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "report"))
    if digest(ROOT / "PLAN.md") != PLAN_HASH:
        raise ValueError("unexpected protocol hash")
    (lock if parser.parse_args().stage == "lock" else report)()
