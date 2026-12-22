"""Paired correlation sweep. Lock all validation decisions before scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

import dispatch_sim as ds
import numpy as np
from review_ties import nominate, outside
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "analysis" / "nomination"
OUT = STUDY / "sweep"
PLAN = "a8456c51b0f9f30a08553a4c90835f7911a20ade493253f0cac08f47d182772e"
RHO = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
SEEDS = range(894000, 894500)
METHODS = ("p0", "p0_banzhaf", "p0_p1", "p1", "mean", "center", "uniform")
CHECKS = ("dispatch_sim.py", "segment.py", "dispatch_menu.py", "review_ties.py")


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def specifications():
    ds.require(ds.digest(STUDY / "PLAN.md") == PLAN, "plan mismatch")
    source = Path(__file__).read_text(encoding="utf-8").split("\n# External evaluation")[0]
    return dict(
        plan=PLAN,
        code={name: ds.digest(ROOT / "code" / name) for name in CHECKS},
        selector=sha256(source.encode()).hexdigest(),
        rng="Matched NumPy default_rng(seed).spawn(5) across correlations",
        numpy=np.__version__,
        methods=list(METHODS),
        tie_tolerance=ds.EPS,
        groups="zero-based",
    )


def panels():
    return [(rho, seed) for rho in RHO for seed in SEEDS]


def program(pair):
    """Replayable decisions and SHA-256 of all rational menu switches."""
    rho, seed = pair
    fit, valid, beta, cov = ds.simulate_inputs(seed, rho)
    weights = ds.ridge(*fit)
    a, b = ds.observed(weights, valid)
    actions = ds.validation_rule(a, b)
    eligible = nominate(actions["criteria"])
    ds.require(all(eligible[m] == c for m, c in actions["nominees"].items()), pair)
    record = dict(
        rho=rho,
        seed=seed,
        choices={m: eligible[m] for m in METHODS},
        scores=fingerprint([a, b]),
        menus=fingerprint(actions["menus"]),
    )
    return record, actions, weights, beta, cov


def select(pair):
    return program(pair)[0]


def batch(fn, rows, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, out in enumerate(pool.map(fn, rows, chunksize=12), 1):
            if k % len(SEEDS) == 0:
                print(fn.__name__, k, flush=True)
            yield out


def lock(workers):
    spec = specifications()
    OUT.mkdir(exist_ok=True)
    content = dict(**spec, records=list(batch(select, panels(), workers)))
    path = OUT / "lock.json"
    data = (json.dumps(content, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.exists():
        ds.require(path.read_bytes() == data, "new decisions disagree with lock")
    else:
        path.write_bytes(data)
        (OUT / "lock.sha256").write_bytes((ds.digest(path) + "\n").encode())
    print("Verified lock", ds.digest(path), flush=True)


def locked():
    path = OUT / "lock.json"
    ds.require(ds.digest(path) == (OUT / "lock.sha256").read_text().strip(), "lock hash")
    spec = json.loads(path.read_bytes())
    records = spec.pop("records")
    ds.require(spec == specifications(), "selection changed")
    ds.require([(r["rho"], r["seed"]) for r in records] == panels(), "panel inventory")
    return records


# External evaluation
METRICS = ("L", "Rv")
CONTRASTS = (
    ("p0_p1", "p0"),
    ("p1", "p0_p1"),
    ("p1", "p0"),
    ("p1", "mean"),
    ("p0_banzhaf", "p0"),
    ("p0_p1", "p0_banzhaf"),
    ("p1", "center"),
    ("p1", "uniform"),
)


def score(record):
    """Rebuild and verify the frozen menus, then evaluate on population scores."""
    rho, seed = record["rho"], record["seed"]
    check, actions, weights, beta, cov = program((rho, seed))
    ds.require(check == record, ("lock replay", rho, seed))
    truth = ds.population(weights, beta, cov)
    opportunity = ds.solve_segment(*truth)
    policy = ds.evaluate(actions["menus"], *truth)
    frozen = {d: policy[d]["policy"] for d in ds.PAIRS}
    oracle = opportunity["risks"]
    ds.require(all(oracle[d] <= frozen[d] + ds.EPS for d in ds.PAIRS), "oracle")
    # For every correlation audit the first fit by augmented least squares,
    # verify all menu switches by brute force, and replay opportunity witnesses.
    if seed == SEEDS.start:
        fit, valid, _, _ = ds.simulate_inputs(seed, rho)
        a, b = ds.observed(ds.ridge(*fit), valid)
        row = dict(
            rho=rho, seed=seed, a=a, b=b,
            menus={str(d): stages for d, stages in actions["menus"].items()},
        )
        ds.replay(row)
        ds.check_menu(row, truth, policy)
        err = ds.crosscheck(
            *truth, ds.PAIRS, oracle, [opportunity["witnesses"][d] for d in ds.PAIRS]
        )
        ds.require(err <= ds.EPS, (seed, rho, err))
    out = []
    for metric, risks in (("L", frozen), ("Rv", oracle)):
        costs = ds.conditional(risks)["p1"]
        second = ds.costs_independent(risks)["p1"]
        ds.require(np.max(np.abs(second - costs)) <= ds.EPS, "backup matrix")
        out.append(dict(
            rho=rho, seed=seed, metric=metric,
            **{f"g{i}": v for i, v in enumerate(costs)},
            **{m: fmean(costs[i] for i in v) for m, v in record["choices"].items()},
        ))
    return out


def estimate(values, field):
    n = len(values)
    center = fmean(values)
    se = stdev(values) / sqrt(n)
    radius = t.ppf(0.975, n - 1) * se
    return dict(n=n, **{field: center}, se=se, low=center - radius, high=center + radius)


def contrast(values, rho, metric, left, right):
    return dict(
        rho=rho, metric=metric, left=left, right=right,
        **estimate(values, "delta"),
        wins=sum(x < -ds.EPS for x in values),
        ties=sum(abs(x) <= ds.EPS for x in values),
        losses=sum(x > ds.EPS for x in values),
    )


def summarize(values, records):
    grouped = {(r["rho"], r["metric"], r["seed"]): r for r in values}
    ds.require(len(grouped) == len(values) == len(panels()) * 2, "outcomes")
    means, contrasts, events = [], [], []
    changes = {}
    for rho in RHO:
        picked = [outside(r["choices"]) for r in records if r["rho"] == rho]
        events.append(dict(
            rho=rho, n=len(picked),
            any_outside=sum(x["any_outside"] for x in picked),
            only_outside=sum(x["only_outside"] for x in picked),
            mass=fmean(x["outside_probability"] for x in picked),
        ))
        for metric in METRICS:
            rows = [grouped[rho, metric, seed] for seed in SEEDS]
            for method in METHODS:
                means.append(dict(
                    rho=rho, metric=metric, method=method,
                    **estimate([r[method] for r in rows], "mean"),
                ))
            for a, b in CONTRASTS:
                diff = [r[a] - r[b] for r in rows]
                contrasts.append(contrast(diff, rho, metric, a, b))
                if (metric, a, b) == ("L", "p1", "p0"):
                    changes[rho] = diff
    difference = [a - b for a, b in zip(changes[0.95], changes[0], strict=True)]
    primary = dict(**contrast(difference, 0.95, "L", "p1", "p0"), baseline_rho=0.0)
    return {
        "summary.csv": means, "contrasts.csv": contrasts,
        "outside.csv": events, "primary.csv": [primary],
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(workers):
    records = locked()
    values = [row for pair in batch(score, records, workers) for row in pair]
    tables = dict(summarize(values, records), **{"costs.csv": values})
    for name, rows in tables.items():
        write_csv(OUT / name, rows)
    ds.dump(OUT / "audit.json", dict(
        lock=ds.digest(OUT / "lock.json"),
        plan=PLAN,
        outputs={name: ds.digest(OUT / name) for name in tables},
        rows={name: len(rows) for name, rows in tables.items()},
        script=ds.digest(Path(__file__)),
        panels=len(records),
        nominations="Worst conditional excess for each nominee, uniformly averaged over validation ties.",
        checks="All decisions, scores and menus matched their hashes. All opportunity bounds and backup matrices checked. First seed at each rho also checked by augmented least squares, action witnesses and brute-force policy switches.",
        intervals="Student t, 499 df. The primary change pairs each seed at .95 with itself at 0. Others pointwise.",
    ))
    print(tables["primary.csv"][0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["lock", "report"])
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    (lock if args.stage == "lock" else report)(args.workers)
