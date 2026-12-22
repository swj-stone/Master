"""Lock Segment choices, then audit and evaluate the Gaussian mechanism study.

Run with "lock" to use only the two validation tables. Run with "report" to
verify the lock, recover the simulated pairs and evaluate the frozen choices.
Each Monte Carlo unit is a seed. Feature summaries first average over groups
within each seed. Distribution quantiles describe the pooled groups only.
"""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb, fsum, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

from commitment import profile
from fronts import front, hv
from segment import solve_segment


CODE = Path(__file__).resolve().parent
DATA = CODE.parent / "analysis" / "regret"
PLAN = CODE.parent / "analysis" / "cohorts" / "PLAN.md"
OUT = PLAN.parent / "mechanism"
N = 8
EPS = 1e-12
START = {"independent": 742100, "substitutes": 742300}
GROUPS = range(N)
MASKS = range(1 << N)
ACTIONS = {r: [d for d in MASKS if d.bit_count() == r] for r in range(4)}
WEIGHTS = [1 / N] * N + [0.1]
GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def panels():
    for design, start in START.items():
        for seed in range(start, start + 200):
            yield design, seed, f"{design}-{seed}.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, path)
    return json.loads(raw)


def write_json(name, record):
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (OUT / name).write_text(text, encoding="utf-8")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validation(path, design, seed, expected=None):
    row = read_json(path, expected)
    require(
        set(row) == {"dataset", "fold", "task", "n", "first", "second", "var_y"}, path
    )
    require((row["dataset"], row["fold"], row["n"]) == (design, seed, N), path)
    tables = np.asarray([row["first"], row["second"]], dtype=float)
    require(tables.shape == (2, 256) and np.isfinite(tables).all(), path)
    return row, np.clip(tables, 0, 1)


def tied(scores):
    best = min(scores.values())
    return sorted(k for k, v in scores.items() if v <= best + EPS)


def singleton_sums(risks, r):
    """Rank by the single-deletion problem, independently of the joint profile."""
    return {d: fsum(risks[b] for b in ACTIONS[1] if b & d) for d in ACTIONS[r]}


def lock():
    """Stage one has no access to the pair map, coefficients or population utilities."""
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "lock.json").exists(), "a validation lock already exists")
    inputs, risk_rows, decisions = {}, [], []
    for design, seed, name in panels():
        path = DATA / "fresh" / name
        inputs[name] = digest(path)
        _, (a, b) = validation(path, design, seed, inputs[name])
        for r in (1, 2, 3):
            key = dict(design=design, seed=seed, r=r)
            solved = solve_segment(a, b, N, r)
            scores = solved["risks"]
            require(set(scores) == set(ACTIONS[r]), key)
            for d, risk in scores.items():
                risk_rows.append(
                    dict(**key, mask=d, risk=risk, witness=solved["witnesses"][d])
                )
            if r == 1:
                singles = scores
                continue
            for method, costs in (
                ("joint", scores),
                ("singleton", singleton_sums(singles, r)),
            ):
                ds = tied(costs)
                decisions.append(
                    dict(**key, method=method, objective=min(costs.values()), masks=ds)
                )
    write_csv("risks.csv", risk_rows)
    write_csv("decisions.csv", decisions)
    files = ["risks.csv", "decisions.csv"]
    record = dict(
        inputs=inputs,
        plan=digest(PLAN),
        code={p.name: digest(p) for p in (Path(__file__), CODE / "segment.py")},
        outputs={name: digest(OUT / name) for name in files},
        tolerance=EPS,
        design="Minimize joint R_r or the sum of r separate R_1 scores before reading population data.",
        counts=dict(panels=len(inputs), risks=len(risk_rows), decisions=len(decisions)),
    )
    write_json("lock.json", record)
    key = digest(OUT / "lock.json")
    (OUT / "lock.sha256").write_text(key + "\n", encoding="ascii")
    print("Frozen validation decisions", record["counts"], key, flush=True)


def open_lock():
    key = (OUT / "lock.sha256").read_text(encoding="ascii").strip()
    record = read_json(OUT / "lock.json", key)
    require(
        record["plan"] == digest(PLAN) and record["tolerance"] == EPS, "plan changed"
    )
    for name, value in record["outputs"].items():
        require(digest(OUT / name) == value, name)
    require(
        set(record["inputs"]) == {n for _, _, n in panels()}, "validation inventory"
    )
    scores, decisions = {}, {}
    for row in read_csv("risks.csv"):
        key = row["design"], int(row["seed"]), int(row["r"])
        group = scores.setdefault(key, {})
        d = int(row["mask"])
        require(d not in group, key)
        group[d] = float(row["risk"]), float(row["witness"])
    for row in read_csv("decisions.csv"):
        key = row["design"], int(row["seed"]), int(row["r"]), row["method"]
        require(key not in decisions, key)
        decisions[key] = json.loads(row["masks"])
    require(len(decisions) == 1600 and len(scores) == 1200, "incomplete lock")
    return record, scores, decisions


@lru_cache(maxsize=3)
def structure(r):
    feasible = np.array([[s for s in MASKS if not s & d] for d in ACTIONS[r]])
    sizes = np.array([m.bit_count() for m in MASKS])[feasible]
    layers = [
        np.stack([s[z <= j] for s, z in zip(feasible, sizes)]) for j in range(N + 1)
    ]
    return feasible, sizes[:, :, None] >= sizes[:, None, :], layers


def independent_risks(a, b, r, saved):
    """Intersect all linear constraints for a model to win at its own size.

    A switch at any budget involves lines tying at the larger model's own
    size. All such boundaries enter this grid, including challenger knots.
    This verifier does not use the ordered hull construction of solve_segment.
    """
    masks, cheaper, layers = structure(r)
    x, y = a[masks], b[masks]
    left = x[:, :, None] - x[:, None, :]
    right = y[:, :, None] - y[:, None, :]
    possible = ~(cheaper & (left < 0) & (right < 0)).any(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = left / (left - right)
    low = np.where(cheaper & (left < 0) & (right >= 0), crossing, 0).max(axis=2)
    high = np.where(cheaper & (right < 0) & (left >= 0), crossing, 1).min(axis=2)
    ok = possible & (low <= high + 1e-14)
    grid = np.unique(np.r_[low[ok], high[ok], 0.0, 1.0])
    witness = np.array([saved[d][1] for d in ACTIONS[r]])
    require(np.all((0 <= witness) & (witness <= 1)), "invalid witness")
    times = np.r_[grid, witness, GRID]
    tables = a[:, None] + (b - a)[:, None] * times
    values = sum(
        w * tables[m].max(axis=1) for m, w in zip(layers, WEIGHTS, strict=True)
    )
    regrets = values.max(axis=0) - values
    exact = regrets[:, : len(grid)].max(axis=1)
    attained = regrets[:, len(grid) :].diagonal()
    recorded = np.array([saved[d][0] for d in ACTIONS[r]])
    err = max(np.abs(exact - recorded).max(), np.abs(attained - recorded).max())
    require(err <= EPS, ("independent segment risk", err))
    require(
        tied(dict(zip(ACTIONS[r], exact))) == tied(dict(zip(ACTIONS[r], recorded))),
        "replayed ties",
    )
    return float(err), dict(zip(ACTIONS[r], regrets[:, -len(GRID) :]))


def check_profile(risks, r, p):
    """Verify every state directly and telescope every ordered path."""
    value, marginal, power = p["values"], p["marginals"], p["power"]
    direct = {s: -min(v for d, v in risks.items() if d & s == s) for s in value}
    require(value == direct, "completion values")
    n_steps = 0
    for k in range(r):
        for i in GROUPS:
            candidates = []
            for s in ACTIONS[k]:
                if not s & (1 << i):
                    diff = direct[s | (1 << i)] - direct[s]
                    require(diff == marginal[s][i] and diff <= 0, "invalid marginal")
                    candidates.append(diff)
                    n_steps += 1
            require(power[k][i] == min(candidates), "minimum marginal")
            if k:
                require(power[k][i] <= power[k - 1][i], "power increased")
    errors, slack = [], []
    for d, risk in risks.items():
        excess = risk + direct[0]
        members = [i for i in GROUPS if d & (1 << i)]
        lower = max(-power[0][i] for i in members)
        for order in permutations(members):
            mask, costs = 0, []
            for i in order:
                costs.append(-marginal[mask][i])
                mask |= 1 << i
            require((max(costs) == 0) == (excess == 0), "zero path")
            upper = -fsum(power[k][i] for k, i in enumerate(order))
            errors.append(abs(excess - fsum(costs)))
            slack.extend((excess - lower, upper - excess))
    require(max(errors) <= EPS and min(slack) >= -EPS, "prefix bound")
    return dict(
        actions=len(risks),
        paths=len(errors),
        steps=n_steps,
        states=len(direct),
        max_path_error=max(errors),
        min_slack=min(slack),
    )


def pair_map(design, seed, truth):
    order = np.random.default_rng(seed).spawn(4)[0].permutation(N)
    beta = np.array([1, 0, 0.75, 0, 0.5, 0, 0.25, 0])[order]
    rho = 0.95 if design == "substitutes" else 0.0
    blocks = order // 2
    cov = np.where(blocks[:, None] == blocks, rho, 0.0)
    np.fill_diagonal(cov, 1.0)
    require(
        np.array_equal(cov, truth["cov"]) and np.array_equal(beta, truth["beta"]), seed
    )
    mate = {i: int(np.flatnonzero(order == (order[i] ^ 1))[0]) for i in GROUPS}
    pairs = [(1 << i) | (1 << mate[i]) for i in GROUPS if i < mate[i]]
    require(len(pairs) == 4 and sum(pairs) == 255, "invalid pairing")
    return beta, blocks, mate, pairs


def matched(marginal, i, partner, others, k):
    """Swap the paired predecessor for one of three alternatives of its role.

    At k=2, hold the extra predecessor fixed within each swap. All five
    possible extra groups are used for each of the three comparisons.
    """
    own, control = [], []
    for h in others:
        rest = [j for j in GROUPS if j not in (i, partner, h)]
        for extra in combinations(rest, k - 1):
            prefix = sum(1 << j for j in extra)
            own.append(-marginal[prefix | (1 << partner)][i])
            control.append(-marginal[prefix | (1 << h)][i])
    require(len(own) == 3 * comb(5, k - 1), "matched controls")
    return fmean(own), fmean(control), fmean(own) - fmean(control)


def features(meta, profile_data, beta, blocks, mate, singles):
    p, m = profile_data["power"], profile_data["marginals"]
    rows = []
    for i in GROUPS:
        partner = mate[i]
        others = [
            h for h in GROUPS if h != partner and (beta[h] == 0) == (beta[partner] == 0)
        ]
        worst = [j for j in GROUPS if j != i and m[1 << j][i] <= p[1][i] + EPS]
        paired, control, gap = matched(m, i, partner, others, 1)
        delta = p[0][i] - p[1][i]
        row = dict(
            **meta,
            group=i,
            block=int(blocks[i]),
            role="signal" if beta[i] else "proxy",
            coefficient=beta[i],
            partner=partner,
            R1=singles[1 << i],
            P0=p[0][i],
            P1=p[1][i],
            delta=delta,
            delta_positive=int(delta > EPS),
            mate_cost=paired,
            control_cost=control,
            mate_gap=gap,
            worst_predecessors=worst,
            mate_worst=int(partner in worst),
            mate_worst_share=int(partner in worst) / len(worst),
        )
        if meta["r"] == 3:
            paired, control, gap = matched(m, i, partner, others, 2)
            row.update(
                P2=p[2][i],
                delta2=p[1][i] - p[2][i],
                mate_cost2=paired,
                control_cost2=control,
                mate_gap2=gap,
            )
        rows.append(row)
    return rows


def policy_rows(meta, validation_risks, chosen, pairs, center, population, grids):
    actions = ACTIONS[meta["r"]]
    achieved, frozen, erased = {}, {}, {}
    for d in actions:
        candidates = {s: center[s] for s in MASKS if not s & d}
        fixed = front(candidates, N)
        achieved[d] = hv({s: population[s] for s in candidates}, N)
        frozen[d] = hv({s: population[s] for s in fixed}, N)
        erased[d] = sum(d & pair == pair for pair in pairs)
        require(frozen[d] <= achieved[d] + EPS and erased[d] <= 1, "population HV")
    ideal = max(achieved.values())
    best = min(validation_risks.values())
    require(sum(erased.values()) == 4 * comb(6, meta["r"] - 2), "pair frequency")
    rows = []
    for method, ds in chosen.items():
        risk = fmean(validation_risks[d] for d in ds)
        regret = fmean(ideal - achieved[d] for d in ds)
        row = dict(
            **meta,
            method=method,
            ties=len(ds),
            erase_pair=fmean(erased[d] for d in ds),
            validation_risk=risk,
            validation_excess=risk - best,
            population_regret=regret,
            population_minus_validation=regret - risk,
            frozen_hv=fmean(frozen[d] for d in ds),
            retained_r2=fmean(population[255 ^ d] for d in ds),
        )
        for j, t in enumerate(GRID):
            row[f"validation_t{int(100 * t)}"] = fmean(grids[d][j] for d in ds)
        rows.append(row)
    return rows


def complete(rows):
    """Allow blank k=2 measures for r=2 without treating them as zero."""
    keys = dict.fromkeys(k for row in rows for k in row)
    return [{**keys, **row} for row in rows]


def aggregate(rows):
    counts = len(rows)
    require(counts == 200, "expected 200 draws per design")
    out = {"draws": counts}
    for k in rows[0]:
        values = np.array([x[k] for x in rows])
        out[k] = fmean(values)
        out[k + "_se"] = float(np.std(values, ddof=1) / sqrt(counts))
    return out


def summarize(profiles, policies):
    summaries, distribution, methods, units = [], [], [], []
    for design in START:
        for r in (2, 3):
            meta = dict(design=design, r=r)
            seeds = range(START[design], START[design] + 200)
            g = [x for x in profiles if x["design"] == design and x["r"] == r]
            h = [x for x in policies if x["design"] == design and x["r"] == r]
            fields = [
                k
                for k in g[0]
                if k
                not in (
                    "design",
                    "r",
                    "seed",
                    "group",
                    "block",
                    "role",
                    "coefficient",
                    "partner",
                    "worst_predecessors",
                )
            ]
            by_seed = []
            for seed in seeds:
                members = [x for x in g if x["seed"] == seed]
                require(len(members) == N, seed)
                means = {k: fmean(row[k] for row in members) for k in fields}
                by_seed.append(means)
                units.append(dict(**meta, seed=seed, **means))
            summaries.append(dict(**meta, **aggregate(by_seed)))
            for k in ("delta", "mate_gap", "delta2", "mate_gap2"):
                if k not in fields:
                    continue
                values = [row[k] for row in g]
                distribution.append(
                    dict(
                        **meta,
                        metric=k,
                        groups=len(values),
                        mean=fmean(values),
                        **{
                            f"q{q}": float(np.percentile(values, q))
                            for q in (0, 10, 25, 50, 75, 90, 100)
                        },
                    )
                )
            data = {(x["method"], x["seed"]): x for x in h}
            keep = [k for k in h[0] if k not in ("design", "r", "seed", "method")]
            for method in ("joint", "singleton", "joint_minus_singleton"):
                decisions = []
                for seed in seeds:
                    if method == "joint_minus_singleton":
                        decisions.append(
                            {
                                k: data["joint", seed][k] - data["singleton", seed][k]
                                for k in keep
                            }
                        )
                    else:
                        decisions.append({k: data[method, seed][k] for k in keep})
                methods.append(dict(**meta, method=method, **aggregate(decisions)))
    write_csv("profile_summary.csv", complete(summaries))
    write_csv("profile_draws.csv", complete(units))
    write_csv("distribution.csv", distribution)
    write_csv("policy_summary.csv", methods)
    return summaries, methods


def report():
    record, frozen, choices = open_lock()
    profiles, policies, checks = [], [], []
    truth_hashes = {}
    old_hashes = read_json(DATA / "segment_lock.json")
    for design, seed, name in panels():
        raw, (a, b) = validation(
            DATA / "fresh" / name, design, seed, record["inputs"][name]
        )
        path = DATA / "simulation" / name
        truth_hashes[name] = digest(path)
        truth = read_json(path, truth_hashes[name])
        require(all(truth[k] == v for k, v in raw.items()), name)
        beta, blocks, mate, pairs = pair_map(design, seed, truth)
        old = read_json(DATA / "segment_plans" / name, old_hashes[name])["segment"]
        for r in (1, 2, 3):
            key = design, seed, r
            meta = dict(design=design, seed=seed, r=r)
            saved = frozen[key]
            require(set(saved) == set(ACTIONS[r]), key)
            risks = {d: entry[0] for d, entry in saved.items()}
            err, grids = independent_risks(a, b, r, saved)
            p = profile(risks, N, r)
            checks.append(
                dict(**meta, max_risk_error=err, **check_profile(risks, r, p))
            )
            if r == 1:
                singles = risks
                continue
            if r == 2:
                require(
                    max(abs(old["risks"][str(d)] - risks[d]) for d in risks) <= EPS,
                    name,
                )
                require(old["selected"] == tied(risks), "old decisions")
            selected = {
                method: choices[key + (method,)] for method in ("joint", "singleton")
            }
            require(selected["joint"] == tied(risks), "frozen joint masks")
            require(
                selected["singleton"] == tied(singleton_sums(singles, r)),
                "frozen R1 masks",
            )
            profiles.extend(features(meta, p, beta, blocks, mate, singles))
            policies.extend(
                policy_rows(
                    meta,
                    risks,
                    selected,
                    pairs,
                    (a + b) / 2,
                    truth["population"],
                    grids,
                )
            )
    write_csv("profiles.csv", complete(profiles))
    write_csv("policies.csv", policies)
    write_csv("checks.csv", checks)
    summaries, methods = summarize(profiles, policies)
    write_json("population_hashes.json", truth_hashes)
    names = [
        "risks.csv",
        "decisions.csv",
        "profiles.csv",
        "policies.csv",
        "checks.csv",
        "profile_draws.csv",
        "profile_summary.csv",
        "distribution.csv",
        "policy_summary.csv",
        "population_hashes.json",
    ]
    audit = dict(
        lock=digest(OUT / "lock.json"),
        plan=digest(PLAN),
        old_lock=digest(DATA / "segment_lock.json"),
        code={
            name: digest(CODE / name)
            for name in (
                "segment.py",
                "commitment.py",
                "fronts.py",
                Path(__file__).name,
            )
        },
        files={name: digest(OUT / name) for name in names},
        verification="Every Segment risk and witness checked against simultaneous exact-size linear inequalities. Every profile checked by direct completions. All r=2 joint results matched the previous lock.",
        panels=len(truth_hashes),
        profiles=len(profiles),
        policies=len(policies),
        by_r={
            r: {
                k: sum(x[k] for x in checks if x["r"] == r)
                for k in ("actions", "states", "steps", "paths")
            }
            for r in (1, 2, 3)
        },
        max_path_error=max(x["max_path_error"] for x in checks),
        max_risk_error=max(x["max_risk_error"] for x in checks),
        min_slack=min(x["min_slack"] for x in checks),
        aggregation="Uniform mean over selected masks. Paired differences are joint minus singleton. SE is the sample SD across 200 seed-level observations divided by sqrt(200). Group quantiles are descriptive.",
        mechanism="For each focal group, compare its mate with the other three of that role. At k=2 each swap holds one of five further predecessors fixed. Worst membership includes ties. Worst share splits ties uniformly.",
        tolerance=EPS,
    )
    write_json("audit.json", audit)
    for x in summaries:
        print(
            x["design"],
            x["r"],
            {
                k: round(x[k], 8)
                for k in (
                    "delta",
                    "delta_se",
                    "mate_cost",
                    "control_cost",
                    "mate_gap",
                    "mate_gap_se",
                    "mate_worst_share",
                    "delta2",
                    "mate_gap2",
                    "mate_gap2_se",
                )
                if k in x
            },
        )
    for x in methods:
        print(
            x["design"],
            x["r"],
            x["method"],
            {
                k: round(x[k], 8)
                for k in (
                    "erase_pair",
                    "erase_pair_se",
                    "validation_excess",
                    "population_regret",
                    "population_regret_se",
                )
            },
        )
    print("Independent verification", audit["by_r"], audit["max_risk_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "report"))
    {"lock": lock, "report": report}[parser.parse_args().stage]()
