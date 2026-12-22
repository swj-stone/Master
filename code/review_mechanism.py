"""Audit the Figure 2a predecessor matrix and the earlier common-signal study."""

import csv
import json
from hashlib import sha256
from itertools import combinations
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from cohort_mechanism import independent_risks
from dispatch_study import costs
from segment import EPS, solve_segment

BASE = Path(__file__).resolve().parents[1] / "analysis"
OUT = BASE / "review" / "mechanism"
COHORT = BASE / "cohorts"
OLD = COHORT / "mechanism"
SIM = BASE / "regret"
NEW = BASE / "dispatch"
GROUPS = range(8)
ACTIONS = {k: [m for m in range(256) if m.bit_count() == k] for k in range(4)}
LAYERS = {
    r: [
        np.array(
            [
                [s for s in range(256) if not d & s and s.bit_count() <= b]
                for d in ACTIONS[r]
            ]
        )
        for b in GROUPS
    ]
    for r in (2, 3)
}
WEIGHT = np.array([1 / 8] * 7 + [1 / 8 + 0.1])


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input changed: {path}")


def read(path, expected=None):
    if expected:
        check(path, expected)
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ties(values, largest=False):
    best = (max if largest else min)(values.values())
    return sorted(k for k, v in values.items() if abs(v - best) <= EPS)


def predecessor_costs(risk):
    """Return unscaled costs by focal group i and predecessor h, zero-based."""
    groups = range(max(risk).bit_length())
    best = [min(v for d, v in risk.items() if d & (1 << i)) for i in groups]
    initial = [v - min(best) for v in best]
    matrix = [
        {h: risk[(1 << i) | (1 << h)] - best[h] for h in groups if i != h}
        for i in groups
    ]
    return initial, matrix


def example():
    evidence = read(NEW / "evidence.json")

    def source(folder):
        key = f"{folder}/breast_cancer-0.json"
        return read(NEW / key, evidence[key])

    meta = source("meta")
    plan = source("decisions")
    assert (
        meta["validation_sha256"]
        == plan["validation"]
        == evidence["validation/breast_cancer-0.json"]
    )
    groups = meta["groups"]
    assert (
        len(groups) == 8
        and len({v for g in groups for v in g}) == sum(map(len, groups)) == 30
    )
    chosen = plan["regimes"]["pc"]
    risk = {int(k): v for k, v in chosen["risks"].items()}
    game = source("validation")["regimes"]["pc"]
    x, y = np.array(game["first"]), np.array(game["second"])
    exact = solve_segment(x, y)
    assert (
        set(risk) == set(ACTIONS[2])
        and exact["selected"] == ties(risk) == chosen["chosen"]["segment"]
    )
    assert max(abs(v - exact["risks"][d]) for d, v in risk.items()) <= EPS
    err, _ = independent_risks(
        x, y, 2, {d: (v, exact["witnesses"][d]) for d, v in risk.items()}
    )
    initial, matrix = predecessor_costs(risk)
    conditional = [max(m.values()) for m in matrix]
    expected = costs(risk)
    for k, values in [
        ("p0", initial),
        ("p1", conditional),
        ("mean", [fmean(m.values()) for m in matrix]),
    ]:
        assert expected[k] == values
        assert ties(dict(enumerate(values))) == chosen["backups"][k]
    report = []
    for i in GROUPS:
        assert conditional[i] + EPS >= initial[i]
        report.append(
            dict(
                group=i + 1,
                initial=initial[i],
                conditional=conditional[i],
                jump=conditional[i] - initial[i],
                worst_predecessors=json.dumps([h + 1 for h in ties(matrix[i], True)]),
                members=json.dumps(groups[i]),
            )
        )
    save("example.csv", report)
    save(
        "matrix.csv",
        [
            {"nominee": i + 1, **{f"h{h + 1}": matrix[i].get(h) for h in GROUPS}}
            for i in GROUPS
        ],
    )
    save(
        "pairs.csv",
        [
            dict(i=i + 1, h=h + 1, validation_risk=risk[(1 << i) | (1 << h)])
            for i, h in combinations(GROUPS, 2)
        ],
    )
    return dict(
        max_risk_error=err,
        locked_decision_sha256=evidence["decisions/breast_cancer-0.json"],
        initial=[i + 1 for i in chosen["backups"]["p0"]],
        conditional=[i + 1 for i in chosen["backups"]["p1"]],
    )


def envelope(raw, r):
    """Weighted envelope payoff. Columns 7 and 8 agree since r is positive."""
    u = np.clip(raw, 0.0, 1.0)
    values = np.array([u[layer].max(axis=1) for layer in LAYERS[r]]).T
    return dict(zip(ACTIONS[r], values @ WEIGHT, strict=True))


def signatures(raw, actions):
    """All optimal integer model masks at every budget, even when utilities tie."""
    u = np.clip(raw, 0.0, 1.0)
    results = set()
    for d in actions:
        budgets = []
        for b in range(9):
            feasible = [s for s in range(256) if not s & d and s.bit_count() <= b]
            best = max(u[s] for s in feasible)
            budgets.append(tuple(s for s in feasible if u[s] == best))
        results.add(tuple(budgets))
    return results


def stage_costs(risks, r, permutation, archived):
    """Direct minimum over feasible completions at each possible prefix."""
    optimum = {
        p: min(v for d, v in risks.items() if p & d == p)
        for size in range(r + 1)
        for p in ACTIONS[size]
    }
    costs = []
    for i, member in enumerate(permutation):
        bit = 1 << i
        partner = permutation.index(member ^ 1)
        controls = [
            j for j, a in enumerate(permutation) if a % 2 != member % 2 and j != partner
        ]
        margins = {
            p: optimum[p | bit] - optimum[p]
            for p in optimum
            if not p & bit and p.bit_count() < r
        }
        stage = [max(margins[p] for p in ACTIONS[k] if not p & bit) for k in range(r)]
        assert stage == sorted(stage)
        src = archived[i]
        assert int(src["partner"]) == partner
        assert json.loads(src["worst_predecessors"]) == ties(
            {j: margins[1 << j] for j in GROUPS if i != j}, largest=True
        )
        for k, v in enumerate(stage):
            assert abs(v + float(src[f"P{k}"])) <= EPS
        row = {f"cost{k}": v for k, v in enumerate(stage)}
        for k in range(1, r):
            # Swap only the designated predecessor. The shared prefix is unchanged.
            pairs = [
                (margins[p | (1 << partner)], margins[p | (1 << h)])
                for h in controls
                for p in ACTIONS[k - 1]
                if not p & (bit | (1 << h) | (1 << partner))
            ]
            assert len(pairs) == (3 if k == 1 else 15)
            label = "" if k == 1 else "2"
            for j, field in enumerate(["mate_cost", "control_cost"]):
                value = fmean(x[j] for x in pairs)
                row[field + label] = value
                assert abs(float(src[field + label]) - value) <= EPS
            row["mate_gap" + label] = fmean(x - y for x, y in pairs)
        costs.append(row)
    return {k: fmean(x[k] for x in costs) for k in costs[0]}


def aggregate(rows, key):
    result = dict(key)
    assert len(rows) == 200
    for k in rows[0]:
        values = [row[k] for row in rows]
        result[k] = fmean(values)
        result[k + "_se"] = stdev(values) / sqrt(len(rows))
    return result


def check_endpoints(game, sim, plan, chosen, rho, seed, cert):
    left, right = (envelope(game[k], 2) for k in ("first", "second"))
    costs = {
        d: max(max(left.values()) - left[d], max(right.values()) - right[d])
        for d in left
    }
    ends = ties(costs)
    assert chosen == sorted(plan["chosen"]["segment"])
    assert ends == sorted(plan["chosen"]["two_views"])
    changed = ends != chosen
    assert changed == bool(int(cert["changed"]))
    u = sim["population"]
    values = envelope(u, 2)
    delta = fmean(values[d] for d in ends) - fmean(values[d] for d in chosen)
    unchanged = not changed or signatures(u, chosen) == signatures(u, ends)
    if changed and unchanged:
        assert len(signatures(u, chosen + ends)) == 1
    if unchanged:
        assert abs(delta) <= EPS
    return dict(
        rho=rho,
        seed=seed,
        segment=json.dumps(chosen),
        endpoints=json.dumps(ends),
        same_choices=int(not changed),
        certified=int(cert["certified"]),
        same_winners=int(unchanged),
        regret_difference=delta,
        lower_regret="Segment"
        if delta < -EPS
        else "Endpoints"
        if delta > EPS
        else "tie",
    )


def study():
    hashes = read(COHORT / "evidence.json")
    for k, v in hashes.items():
        if k.startswith("mechanism/") or k == "certificates.csv":
            check(COHORT / k, v)
    check(SIM / "segment_lock.json", read(OLD / "audit.json")["old_lock"])
    lock = read(OLD / "lock.json")
    population = read(OLD / "population_hashes.json")
    plans = read(SIM / "segment_lock.json")
    risks = {}
    for x in table(OLD / "risks.csv"):
        risks.setdefault((int(x["seed"]), int(x["r"])), {})[int(x["mask"])] = float(
            x["risk"]
        )
    choices = {
        (int(x["seed"]), int(x["r"]), x["method"]): json.loads(x["masks"])
        for x in table(OLD / "decisions.csv")
    }
    profiles = {
        (int(x["seed"]), int(x["r"]), int(x["group"])): x
        for x in table(OLD / "profiles.csv")
    }
    outcomes = {
        (int(x["seed"]), int(x["r"]), x["method"]): x
        for x in table(OLD / "policies.csv")
    }
    certs = {
        int(x["fold"]): x
        for x in table(COHORT / "certificates.csv")
        if x["regime"] == "simulation"
    }
    assert len(certs) == len(population) == 400
    assert set(population) == set(lock["inputs"]) <= set(plans)
    assert (
        len(choices) == len(outcomes) == 1600
        and len(profiles) == 6400
        and len(risks) == 1200
    )
    contrast, checks = [], []
    for design, rho, first in [
        ("independent", 0.0, 742100),
        ("substitutes", 0.95, 742300),
    ]:
        cells = {2: [], 3: []}
        for seed in range(first, first + 200):
            filename = f"{design}-{seed}.json"
            game = read(SIM / "fresh" / filename, lock["inputs"][filename])
            plan = read(SIM / "segment_plans" / filename, plans[filename])
            sim = read(SIM / "simulation" / filename, population[filename])
            assert plan["validation_sha256"] == lock["inputs"][filename]
            assert all(sim[k] == v for k, v in game.items())
            order = np.random.default_rng(seed).spawn(4)[0].permutation(8).tolist()
            blocks = [
                sum(1 << i for i, a in enumerate(order) if a // 2 == k)
                for k in range(4)
            ]
            assert sim["beta"] == [[1, 0, 0.75, 0, 0.5, 0, 0.25, 0][a] for a in order]
            assert sim["cov"] == [
                [1 if a == b else rho if a // 2 == b // 2 else 0 for b in order]
                for a in order
            ]
            for r in (2, 3):
                profile = [profiles[seed, r, i] for i in GROUPS]
                risk = risks[seed, r]
                result = stage_costs(risk, r, order, profile)
                payoff = envelope(sim["population"], r)
                sing = {
                    d: fsum(v for bit, v in risks[seed, 1].items() if bit & d)
                    for d in risk
                }
                for label, score in [("singleton", sing), ("joint", risk)]:
                    masks = ties(score)
                    assert choices[seed, r, label] == masks
                    policy = outcomes[seed, r, label]
                    regret = fmean(max(payoff.values()) - payoff[d] for d in masks)
                    erase = fmean(
                        int(any(d & pair == pair for pair in blocks)) for d in masks
                    )
                    assert abs(regret - float(policy["population_regret"])) <= EPS
                    assert abs(erase - float(policy["erase_pair"])) <= EPS
                    result[label + "_regret"] = regret
                    result[label + "_erase"] = erase
                result["diff"] = result["joint_regret"] - result["singleton_regret"]
                cells[r].append(result)
                if r == 2:
                    checks.append(
                        check_endpoints(
                            game, sim, plan, ties(risk), rho, seed, certs[seed]
                        )
                    )
        for r, rows in cells.items():
            contrast.append(aggregate(rows, dict(rho=rho, r=r)))
    fields = dict.fromkeys(k for row in contrast for k in row)
    save("comparisons.csv", [{**fields, **x} for x in contrast])
    save("endpoint_pairs.csv", checks)
    changed = [x for x in checks if not x["same_choices"]]
    return dict(
        panels=len(checks),
        certified=sum(x["certified"] for x in checks),
        same_choices=len(checks) - len(changed),
        changed=len(changed),
        changed_same_winners=sum(x["same_winners"] for x in changed),
        changed_by_lower_regret={
            k: sum(x["lower_regret"] == k for x in changed)
            for k in ("Segment", "Endpoints", "tie")
        },
    )


if __name__ == "__main__":
    audit = dict(example=example(), common_signal=study())
    audit["plan_sha256"] = sha256((OUT / "PLAN.md").read_bytes()).hexdigest()
    report = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False)
    (OUT / "audit.json").write_text(report + "\n", encoding="utf8", newline="\n")
    print(report)
