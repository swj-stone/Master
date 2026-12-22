"""Lock decisions and then evaluate deletion rules on external cohorts."""

import argparse
import csv
import hashlib
import json
from math import fsum
from pathlib import Path
from statistics import fmean, median

import numpy as np

from box_regret import solve
from cohort_bound import bounds
from commitment import profile
from fronts import front, hv
from game import evaluate_game, exact_edges
from segment import EPS, solve_segment

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "cohorts"
REGIMES = ("hard", "soft", "iid")
METHODS = (
    "minpi",
    "min_delta",
    "shapley",
    "banzhaf",
    "joint",
    "two_views",
    "coupled",
    "segment",
    "single",
)
N = 8
BITS = [1 << i for i in range(N)]
PAIRS = [m for m in range(256) if m.bit_count() == 2]
KEPT = {d: [s for s in range(256) if not d & s] for d in PAIRS}
MIX = (0, 0.25, 0.5, 0.75, 1.0)
PLAN_HASH = "5fd4071fd5ccddf9ba0d9c23ee59f61b38b6f9543c7a10b73870e439ae173ad4"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (json.dumps(record, allow_nan=False, sort_keys=True) + "\n").encode()
    )
    return digest(path)


def export(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tables(source):
    x = np.array([source["first"], source["second"]], dtype=float)
    if x.shape != (2, 256) or not np.isfinite(x).all():
        raise ValueError("expected two finite eight-group tables")
    return np.clip(x, 0, 1).tolist()


def winners(scores):
    cutoff = min(scores.values()) + EPS
    return sorted(d for d, v in scores.items() if v <= cutoff)


def ranked(values):
    return winners(
        {d: fsum(values[i] for i, b in enumerate(BITS) if b & d) for d in PAIRS}
    )


def marginals(source):
    raw = [(x + y) / 2 for x, y in zip(source["first"], source["second"], strict=True)]
    rows = evaluate_game(dict(enumerate(raw)), exact_edges(N), 0.95, True)["features"]
    return {name: ranked([x[name] for x in rows]) for name in METHODS[:4]}


def mix(a, b, t):
    return [(1 - t) * x + t * y for x, y in zip(a, b, strict=True)]


def fixed_risks(x):
    values = {d: hv({m: x[m] for m in keep}, N) for d, keep in KEPT.items()}
    best = max(values.values())
    return {d: best - v for d, v in values.items()}


def audit_interiors(a, b, solution):
    limits = bounds(a, b)
    risk = solution["risks"]
    endpoint = {d: limits[d][0] for d in PAIRS}
    upper = {d: limits[d][1] for d in PAIRS}
    for d in PAIRS:
        if not endpoint[d] - EPS <= risk[d] <= upper[d] + EPS:
            raise ArithmeticError("invalid envelope certificate")
    ends = winners(endpoint)
    best_e, best_r = min(endpoint.values()), min(risk.values())
    excess = fmean(risk[d] for d in ends) - best_r
    cap = fmean(upper[d] for d in ends) - best_e
    assert -EPS <= excess <= cap + EPS
    return dict(
        endpoints=ends,
        lower=endpoint,
        upper=upper,
        excess=excess,
        certificate=cap,
        changed=int(ends != sorted(solution["selected"])),
        interior=sum(risk[d] > endpoint[d] + EPS for d in PAIRS),
        certified=int(
            all(
                upper[d] <= min(endpoint[c] for c in PAIRS if c != d) + EPS
                for d in ends
            )
        ),
        tight=sum(upper[d] - risk[d] <= EPS for d in PAIRS),
        width=max(upper[d] - endpoint[d] for d in PAIRS),
    )


def choose(source):
    a, b = tables(source)
    mid = mix(a, b, 0.5)
    seg = solve_segment(a, b)
    r1 = solve_segment(a, b, N, 1)["risks"]
    box = solve(
        {s: (min(x, y), max(x, y)) for s, (x, y) in enumerate(zip(a, b))},
        N,
        engine="linear",
    )
    audit = audit_interiors(a, b, seg)
    chosen = marginals(source)
    chosen.update(
        joint=winners(fixed_risks(mid)),
        two_views=audit["endpoints"],
        segment=seg["selected"],
        coupled=sorted(box["selected"]),
        single=ranked([r1[bit] for bit in BITS]),
    )
    assert set(chosen) == set(METHODS)
    costs = profile(seg["risks"], N, 2)
    for d in PAIRS:
        assert seg["risks"][d] <= box["risks"][d] + EPS
    frozen = {d: front({m: mid[m] for m in KEPT[d]}, N) for d in PAIRS}
    return dict(
        chosen=chosen,
        risks=seg["risks"],
        witnesses=seg["witnesses"],
        power=costs["power"],
        singleton=r1,
        audit=audit,
        frozen=frozen,
        box=box["risks"],
    )


def select():
    from bench_data import DATASETS

    files = sorted((ROOT / "validation").glob("*.json"))
    assert {p.name for p in files} == {
        f"{dataset}-{fold}.json" for dataset in DATASETS for fold in range(5)
    }
    hashes = {}
    for path in files:
        src = read(path)
        assert path.stem == f"{src['dataset']}-{src['fold']}"
        record = dict(
            dataset=src["dataset"],
            fold=src["fold"],
            validation=digest(path),
            regimes={k: choose(src["regimes"][k]) for k in REGIMES},
        )
        hashes[path.name] = write(ROOT / "decisions" / path.name, record)
    print("Decision lock", write(ROOT / "decisions.json", hashes), len(hashes), "files")


def compare(plan, test):
    a, b = tables(test)
    seg = solve_segment(a, b)
    risk = seg["risks"]
    grid = [fixed_risks(mix(a, b, t)) for t in MIX]
    mid = mix(a, b, 0.5)
    frozen = {d: hv({m: mid[m] for m in plan["frozen"][str(d)]}, N) for d in PAIRS}
    assert all(risk[d] + EPS >= max(x[d] for x in grid) for d in PAIRS)
    metrics = {}
    for method in METHODS:
        ds = plan["chosen"][method]
        metrics[method] = dict(
            worst=fmean(risk[d] for d in ds),
            hv=fmean(frozen[d] for d in ds),
            validation=fmean(plan["risks"][str(d)] for d in ds),
            **{
                f"t{round(100 * t)}": fmean(view[d] for d in ds)
                for t, view in zip(MIX, grid)
            },
        )
    return dict(
        risks=risk,
        witnesses=seg["witnesses"],
        metrics=metrics,
        audit=audit_interiors(a, b, seg),
    )


def cost_rows(keys, plan, groups):
    risks = {int(d): x for d, x in plan["risks"].items()}
    p0, p1 = plan["power"]
    for i, bit in enumerate(BITS):
        partner = {
            j: risks[bit | b] - min(v for d, v in risks.items() if d & b)
            for j, b in enumerate(BITS)
            if i != j
        }
        assert abs(max(partner.values()) + p1[i]) < EPS and p1[i] <= p0[i] + EPS
        yield dict(
            **keys,
            group=i + 1,
            features=" | ".join(map(str, groups[i])),
            first=-p0[i],
            second=-p1[i],
            delta=p0[i] - p1[i],
            predecessor=" ".join(
                str(j + 1) for j, v in partner.items() if v >= -p1[i] - EPS
            ),
            singleton=plan["singleton"][str(bit)],
        )


def summarize(rows):
    rng = np.random.default_rng(741927)
    datasets = sorted({row["dataset"] for row in rows})
    assert len(datasets) == 10
    resample = rng.integers(0, len(datasets), size=(50000, len(datasets)))
    metrics = list(rows[0])[4:]
    tasks, results = [], []
    for g in REGIMES:
        for task in datasets:
            for m in METHODS:
                group = [
                    v
                    for v in rows
                    if (v["regime"], v["dataset"], v["method"]) == (g, task, m)
                ]
                assert len(group) == 5
                tasks.append(
                    dict(
                        regime=g,
                        dataset=task,
                        method=m,
                        **{k: fmean(v[k] for v in group) for k in metrics},
                    )
                )

        def values(method, metric):
            return np.array(
                [v[metric] for v in tasks if v["regime"] == g and v["method"] == method]
            )

        for m in METHODS:
            x = values(m, "worst")
            diff = values("segment", "worst") - x
            boot = diff[resample].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            results.append(
                dict(
                    regime=g,
                    method=m,
                    mean=fmean(x),
                    median=median(x),
                    mean_se=x[resample].mean(axis=1).std(ddof=1),
                    diff=fmean(diff),
                    paired_se=boot.std(ddof=1),
                    lo=lo,
                    hi=hi,
                    wins=sum(diff < -EPS),
                    ties=sum(abs(diff) <= EPS),
                    losses=sum(diff > EPS),
                    **{k: fmean(values(m, k)) for k in metrics if k != "worst"},
                )
            )
    export("tasks.csv", tasks)
    export("summary.csv", results)


def flat_audit(keys, result):
    return dict(
        **keys,
        **{k: v for k, v in result.items() if k not in ("lower", "upper", "endpoints")},
    )


def evaluate():
    hashes = read(ROOT / "decisions.json")
    assert len(hashes) == 50
    for name, h in hashes.items():
        if (
            digest(ROOT / "decisions" / name) != h
            or digest(ROOT / "validation" / name)
            != read(ROOT / "decisions" / name)["validation"]
        ):
            raise ValueError(f"changed plan for {name}")
    rows, costs, certs = [], [], []
    for name in hashes:
        plan = read(ROOT / "decisions" / name)
        test = read(ROOT / "external" / name)
        meta = read(ROOT / "meta" / name)
        key = dict(dataset=plan["dataset"], fold=plan["fold"])
        assert all(plan[k] == test[k] == meta[k] for k in key)
        result = {}
        for g in REGIMES:
            p = plan["regimes"][g]
            result[g] = compare(p, test["regimes"][g])
            keys = dict(**key, regime=g)
            costs.extend(cost_rows(keys, p, meta["groups"]))
            certs.append(flat_audit(keys, p["audit"]))
            rows.extend(
                dict(**keys, method=m, **scores)
                for m, scores in result[g]["metrics"].items()
            )
        write(
            ROOT / "outcomes" / name,
            dict(
                **key,
                regimes=result,
                decision=hashes[name],
                external=digest(ROOT / "external" / name),
            ),
        )
    export("profiles.csv", costs)
    export("folds.csv", rows)
    summarize(rows)
    bench = ROOT.parent / "regret" / "fresh"
    files = sorted(bench.glob("*.json"))
    assert len(files) == 400
    for path in files:
        src = read(path)
        a, b = tables(src)
        result = solve_segment(a, b)
        report = audit_interiors(a, b, result)
        keys = dict(dataset=src["dataset"], fold=src["fold"], regime="simulation")
        certs.append(flat_audit(keys, report))
    export("certificates.csv", certs)
    assert len(rows) == 1350 and len(costs) == 1200 and len(certs) == 550
    print(
        len(rows),
        "decisions,",
        len(costs),
        "profiles,",
        len(certs) * 28,
        "validation bounds verified",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "evaluate"))
    if digest(ROOT / "PLAN.md") != PLAN_HASH:
        raise ValueError("the protocol differs from its original copy")
    (select if parser.parse_args().stage == "select" else evaluate)()
