"""Backup nominations on two Gaussian cohorts. Lock before evaluating."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import sqrt
import os
from pathlib import Path
from statistics import fmean, stdev

for thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[thread_var] = "1"
import numpy as np

from segment import solve_segment
from dispatch_menu import freeze, evaluate

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent / "analysis" / "dispatch"
OUT = ROOT / "simulation"
PLAN = ROOT / "PLAN.md"
PLAN_HASH = "d5e051513c6479ed9b9a1a287a218f8c79c845a2de74ea2ac2b9951542d2f653"
N = 8
GROUPS = range(N)
BITS = [1 << i for i in GROUPS]
MASKS = range(1 << N)
PAIRS = [d for d in MASKS if d.bit_count() == 2]
METHODS = ("p1", "p0", "mean", "single", "banzhaf", "center", "uniform")
EPS = 1e-12
VAR = 2.875
DESIGNS = {"independent": (812000, 0.0), "correlated": (813000, 0.95)}
SUBSETS = [np.array(list(combinations(GROUPS, k))) for k in range(1, N + 1)]
ELIGIBLE = np.array([[m for m in MASKS if not m & d] for d in PAIRS])
SIZES = np.array([m.bit_count() for m in MASKS])[ELIGIBLE]
SLOTS = [np.stack([m[s <= j] for m, s in zip(ELIGIBLE, SIZES)]) for j in range(7)]
WEIGHTS = (1 / N,) * 6 + (2 / N + 0.1,)


def require(ok, case):
    if not ok:
        raise ValueError(case)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_bytes(
        (json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    )


def export(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def panels():
    for design, (start, rho) in DESIGNS.items():
        for seed in range(start, start + 500):
            yield design, rho, seed


def simulate_inputs(seed, rho):
    """Permutation and each of the four samples use independent streams."""
    perm, fit_a, fit_b, val_a, val_b = np.random.default_rng(seed).spawn(5)
    order = perm.permutation(N)
    base = np.kron(np.eye(4), [[1, rho], [rho, 1]])
    cov = base[np.ix_(order, order)]
    beta = np.array(
        [[1, 0, 0.75, 0, 0.5, 0, 0.25, 0], [0.25, 0, 0.5, 0, 0.75, 0, 1, 0]]
    )[:, order]
    factor = np.linalg.cholesky(cov)

    def sample(generator, env):
        x = generator.standard_normal((64, N)) @ factor.T
        return x, x @ beta[env] + generator.standard_normal(64)

    left, right = sample(fit_a, 0), sample(fit_b, 1)
    fit = tuple(np.concatenate(v) for v in zip(left, right, strict=True))
    return fit, (sample(val_a, 0), sample(val_b, 1)), beta, cov


def ridge(x, y):
    """Solve the normal equations in batches with one batch per subset size."""
    gram, cross = x.T @ x + np.eye(N), x.T @ y
    weights = np.zeros((256, N))
    for cols in SUBSETS:
        ids = (1 << cols).sum(axis=1)
        systems = gram[cols[:, :, None], cols[:, None, :]]
        weights[ids[:, None], cols] = np.linalg.solve(systems, cross[cols, None])[
            :, :, 0
        ]
    return weights


def observed(weights, validation):
    return [
        np.clip(
            1 - np.square(y[:, None] - x @ weights.T).mean(axis=0) / VAR, 0, 1
        ).tolist()
        for x, y in validation
    ]


def conditional(risks):
    """Initial, worst and mean forced costs indexed by the nominated feature."""
    minima = [min(v for d, v in risks.items() if bit & d) for bit in BITS]
    opt = min(minima)
    rows = [
        [risks[bit | other] - minima[j] for j, other in enumerate(BITS) if bit != other]
        for bit in BITS
    ]
    return dict(
        p1=list(map(max, rows)),
        p0=[x - opt for x in minima],
        mean=list(map(fmean, rows)),
    )


def midpoint_risks(mid):
    value = sum(w * mid[m].max(axis=1) for w, m in zip(WEIGHTS, SLOTS, strict=True))
    return dict(zip(PAIRS, (value.max() - value).tolist(), strict=True))


def selected(values):
    cutoff = min(values) + EPS
    return [i for i, v in enumerate(values) if v <= cutoff]


def validation_rule(a, b):
    pair = solve_segment(a, b)
    single = solve_segment(a, b, r=1)
    mid = (np.array(a) + np.array(b)) / 2
    predicted = conditional(pair["risks"])
    predicted["single"] = [single["risks"][bit] for bit in BITS]
    predicted["banzhaf"] = [
        fmean(mid[s | bit] - mid[s] for s in MASKS if not s & bit) for bit in BITS
    ]
    predicted["center"] = conditional(midpoint_risks(mid))["p1"]
    predicted["uniform"] = [0.0] * N
    choices = {method: selected(predicted[method]) for method in METHODS}
    return dict(
        risks=[pair["risks"][d] for d in PAIRS],
        witness=[pair["witnesses"][d] for d in PAIRS],
        single_witness=[single["witnesses"][d] for d in BITS],
        criteria=predicted,
        nominees=choices,
        menus=freeze(a, b),
    )


def chooser_hash():
    source = Path(__file__).read_text(encoding="utf-8").split("\n# Evaluation stage")[0]
    return sha256(source.encode()).hexdigest()


def lock():
    require(digest(PLAN) == PLAN_HASH, "study plan changed")
    OUT.mkdir(exist_ok=True)
    require(not (OUT / "lock.json").exists(), "existing decisions are locked")
    (OUT / "plan.sha256").write_text(PLAN_HASH + "\n", encoding="ascii")
    with (OUT / "validation.jsonl").open("wb") as stream:
        for design, rho, seed in panels():
            fit, samples, _, _ = simulate_inputs(seed, rho)
            a, b = observed(ridge(*fit), samples)
            row = dict(
                design=design, rho=rho, seed=seed, a=a, b=b, **validation_rule(a, b)
            )
            stream.write(
                (
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    manifest = dict(
        plan=PLAN_HASH,
        records=digest(OUT / "validation.jsonl"),
        selection_source=chooser_hash(),
        solver=digest(CODE / "segment.py"),
        draws=1000,
        seeds={k: [n, n + 499] for k, (n, _) in DESIGNS.items()},
        rng="NumPy default_rng(seed).spawn(5), then permutation, fit A, fit D, validation A, validation D",
        numpy=np.__version__,
        penalty=1.0,
        intercept=False,
        variance=VAR,
        cohort_size=64,
        menu=digest(CODE / "dispatch_menu.py"),
        ordering=dict(features=list(GROUPS), pairs=PAIRS),
        controls="Clipped endpoint tables. Banzhaf averages continuous edges of their midpoint.",
        methods=METHODS,
        tie_tolerance=EPS,
    )
    dump(OUT / "lock.json", manifest)
    fingerprint = digest(OUT / "lock.json")
    (OUT / "lock.sha256").write_text(fingerprint + "\n", encoding="ascii")
    print(f"Locked 1,000 validation tables and decisions {fingerprint}", flush=True)


# Evaluation stage
# BLAS must read the worker limits before any numerical library loads.
# ruff: noqa: E402


def locked():
    fingerprint = (OUT / "lock.sha256").read_text(encoding="ascii").strip()
    require(digest(OUT / "lock.json") == fingerprint, "lock mismatch")
    record = json.loads((OUT / "lock.json").read_bytes())
    require(digest(PLAN) == record["plan"] == PLAN_HASH, "protocol changed")
    require(record["selection_source"] == chooser_hash(), "selection code changed")
    require(record["menu"] == digest(CODE / "dispatch_menu.py"), "menu code changed")
    require(record["solver"] == digest(CODE / "segment.py"), "solver changed")
    require(record["records"] == digest(OUT / "validation.jsonl"), "modified choices")
    with (OUT / "validation.jsonl").open("rb") as source:
        rows = [json.loads(line) for line in source]
    require(
        [(x["design"], x["rho"], x["seed"]) for x in rows] == list(panels()),
        "missing seeds",
    )
    return rows


def population(weights, beta, cov):
    """Conditional population generalization of the fitted slopes in each environment."""
    error = weights[None, :, :] - beta[:, None, :]
    mse = 1 + np.sum((error @ cov) * error, axis=2)
    return np.clip(1 - mse / VAR, 0, 1)


def replay(row):
    """Audit every fit and analytic score with another linear algebra path."""
    seed, rho = row["seed"], row["rho"]
    fit, samples, beta, cov = simulate_inputs(seed, rho)
    weights = ridge(*fit)
    require(observed(weights, samples) == [row["a"], row["b"]], seed)
    truth = population(weights, beta, cov)
    rng, *streams = np.random.default_rng(seed).spawn(5)
    perm = rng.permutation(8)
    expected = np.zeros((2, 8))
    pairs = []
    for g in range(4):
        active = int(np.flatnonzero(perm == 2 * g)[0])
        other = int(np.flatnonzero(perm == 2 * g + 1)[0])
        pairs.append(sorted((active, other)))
        expected[:, active] = [1 - 0.25 * g, 0.25 + 0.25 * g]
    require(np.array_equal(beta, expected), "coefficient map")
    require(
        np.array_equal(np.sum((beta @ cov) * beta, axis=1) + 1, [VAR, VAR]),
        "wrong variance",
    )
    draws = []
    for j, generator in enumerate(streams):
        x = generator.normal(size=(64, 8))
        for i, h in pairs:
            x[:, h] = rho * x[:, i] + sqrt(1 - rho * rho) * x[:, h]
        y = x @ expected[j % 2] + generator.normal(size=64)
        draws.append((x, y))
    train = np.vstack([draws[0][0], draws[1][0], np.eye(8)])
    target = np.concatenate([draws[0][1], draws[1][1], np.zeros(8)])
    independent = np.zeros((256, 8))
    for s in range(1, 256):
        cols = [j for j in GROUPS if s & (1 << j)]
        independent[s, cols] = np.linalg.lstsq(train[:, cols], target, rcond=None)[0]
    fit_error = np.max(np.abs(independent - weights))
    observed_error = np.max(
        np.abs(np.array(observed(independent, draws[2:])) - [row["a"], row["b"]])
    )
    error = expected[:, None, :] - independent
    mse = (
        1
        + np.sum(error**2, axis=2)
        + 2 * rho * sum(error[:, :, i] * error[:, :, h] for i, h in pairs)
    )
    analytic_error = np.max(np.abs(truth - np.clip(1 - mse / VAR, 0, 1)))
    require(max(fit_error, observed_error, analytic_error) < 1e-11, ("fit audit", seed))
    return truth, dict(
        fit_error=fit_error,
        validation_error=observed_error,
        population_error=analytic_error,
    )


def check_menu(row, truth, scores):
    """Check validation optimality on both boundaries of every affine piece.

    The population benchmark is computed by brute force separately per
    budget. Each side of a switch is compared using its own deployed models.
    """
    endpoints, choices, owners, labels = [], [], [], []
    for idx, d in enumerate(PAIRS):
        stages = row["menus"][str(d)]
        require(stages[0][0] == 0, "menu start")
        for pos, (num, den, models) in enumerate(stages):
            endnum, endden = stages[pos + 1][:2] if pos + 1 < len(stages) else (1, 1)
            require(0 <= num < den and num * endden < endnum * den, "invalid piece")
            require(
                len(models) == 7
                and all(m.bit_count() <= k and not m & d for k, m in enumerate(models)),
                d,
            )
            endpoints.extend([num / den, endnum / endden])
            choices.extend([models, models])
            owners.extend([idx, idx])
            labels.extend(["right", "left"])
            if 2 * num <= den:
                fixed = models
        endpoints.extend([0, 1, 0.5])
        choices.extend([fixed] * 3)
        owners.extend([idx] * 3)
        labels.extend(["fixed", "fixed", "mid"])
    grid, which = np.unique(endpoints, return_inverse=True)
    choices = np.array(choices)
    owners = np.array(owners)
    labels = np.array(labels)
    endpoints = np.array(endpoints)

    def tables(x, y):
        return x[None, :] + grid[:, None] * (y - x)

    observed_tables = tables(np.array(row["a"]), np.array(row["b"]))
    external = tables(*truth)
    adaptive = (labels == "right") | (labels == "left")
    err = 0.0
    for j, feasible in enumerate(SLOTS):
        use = adaptive | (labels == "mid")
        valid = observed_tables[which[use, None], feasible[owners[use]]].max(axis=1)
        actual = observed_tables[which[use], choices[use, j]]
        err = max(err, np.abs(valid - actual).max())
    oracle = sum(
        w * external[:, m].max(axis=2) for w, m in zip(WEIGHTS, SLOTS, strict=True)
    ).max(axis=1)
    payoff = (external[which[:, None], choices] * WEIGHTS).sum(axis=1)
    losses = oracle[which] - payoff
    for idx, d in enumerate(PAIRS):
        rec = scores[d]
        for key, sub in (
            ("policy", adaptive),
            ("fixed", labels == "fixed"),
            ("mid", labels == "mid"),
        ):
            err = max(err, abs(rec[key] - losses[sub & (owners == idx)].max()))
        witness = (owners == idx) & (endpoints == rec["t"]) & (labels == rec["side"])
        require(witness.any(), "missing witness")
        err = max(err, abs(rec["policy"] - losses[witness].max()))
    require(err <= EPS, ("invalid menu", err))
    return err


def crosscheck(a, b, actions, risks, witness):
    from cohort_mechanism import independent_risks

    saved = {d: (risks[d], t) for d, t in zip(actions, witness, strict=True)}
    error, _ = independent_risks(
        np.asarray(a), np.asarray(b), actions[0].bit_count(), saved
    )
    return error


def costs_independent(risks):
    # Rows are prior withdrawals, columns are candidate backups.
    matrix = np.full((8, 8), np.inf)
    for i, j in combinations(GROUPS, 2):
        matrix[i, j] = matrix[j, i] = risks[BITS[i] | BITS[j]]
    low = matrix.min(axis=1)
    extra = matrix - low[:, None]
    np.fill_diagonal(extra, 0)
    return dict(p1=extra.max(axis=0), p0=low - low.min(), mean=extra.sum(axis=0) / 7)


def check_decisions(row, val):
    a, b = row["a"], row["b"]
    mid = (np.array(a) + b) / 2
    single_risks = dict(zip(BITS, row["criteria"]["single"], strict=True))
    errors = [
        crosscheck(a, b, PAIRS, val, row["witness"]),
        crosscheck(a, b, BITS, single_risks, row["single_witness"]),
    ]
    expected = costs_independent(val)
    signs = np.where(np.arange(256)[:, None] & np.array(BITS), 1, -1)
    expected["banzhaf"] = mid @ signs / 128
    expected["single"] = np.array(list(single_risks.values()))
    expected["center"] = costs_independent(solve_segment(mid, mid)["risks"])["p1"]
    expected["uniform"] = np.zeros(8)
    for method in METHODS:
        errors.append(np.max(np.abs(expected[method] - row["criteria"][method])))
        require(
            selected(expected[method]) == row["nominees"][method], (row["seed"], method)
        )
    require(max(errors) <= EPS, errors)
    return max(errors)


def stability(val, external, nominees):
    error = [external[d] - val[d] for d in PAIRS]
    osc = max(error) - min(error)
    pred = conditional(val)["p1"]
    true = costs_independent(external)["p1"]
    max_err = max(abs(v - t) for v, t in zip(pred, true, strict=True))
    excess = max(true[i] for i in nominees) - min(true)
    require(max_err <= osc + EPS and excess <= 2 * osc + 2 * EPS, "instability")
    return osc, max_err, excess


def assess(row):
    meta = {k: row[k] for k in ("design", "rho", "seed")}
    val = dict(zip(PAIRS, row["risks"], strict=True))
    errors = dict(**meta, decision_error=check_decisions(row, val))
    truth, fit_checks = replay(row)
    errors.update(fit_checks)
    x, y = truth
    solution = solve_segment(x, y)
    opp = solution["risks"]
    errors["opportunity_error"] = crosscheck(
        x, y, PAIRS, opp, [solution["witnesses"][d] for d in PAIRS]
    )
    deployed = evaluate(row["menus"], x, y)
    errors["menu_error"] = check_menu(row, truth, deployed)
    require(
        all(
            opp[d] <= min(deployed[d]["policy"], deployed[d]["fixed"]) + EPS
            for d in PAIRS
        ),
        "oracle dominance",
    )
    matrices = {"validation": val, "opportunity": opp}
    for key in ("policy", "fixed", "mid"):
        matrices[key] = {d: deployed[d][key] for d in PAIRS}
    costs = {key: conditional(matrix)["p1"] for key, matrix in matrices.items()}
    for key, matrix in matrices.items():
        independent = costs_independent(matrix)["p1"]
        require(np.max(np.abs(independent - costs[key])) <= EPS, "forced cost")
        if key != "validation":
            osc, error, excess = stability(val, matrix, row["nominees"]["p1"])
            errors[key + "_osc"] = osc
            errors[key + "_prediction_error"] = error
            errors[key + "_worst_tie_excess"] = excess
    pairs = [
        dict(
            **meta,
            mask=d,
            **{key: v[d] for key, v in matrices.items()},
            opportunity_t=solution["witnesses"][d],
            policy_t=deployed[d]["t"],
            policy_side=deployed[d]["side"],
        )
        for d in PAIRS
    ]
    profiles = [
        dict(
            **meta,
            group=i,
            **{key: v[i] for key, v in costs.items()},
            **{method: v[i] for method, v in row["criteria"].items()},
        )
        for i in GROUPS
    ]
    outcomes = []
    for method in METHODS:
        nominees = row["nominees"][method]
        values = {key: fmean(v[i] for i in nominees) for key, v in costs.items()}
        outcomes.append(
            dict(**meta, method=method, nominees=nominees, ties=len(nominees), **values)
        )
    return outcomes, pairs, profiles, errors, truth


def summary(rows):
    from scipy.stats import t as student

    points, contrasts = [], []
    for design, (start, rho) in DESIGNS.items():
        records = {(x["method"], x["seed"]): x for x in rows if x["design"] == design}
        require(len(records) == 3500, "outcome inventory")
        for key in ("validation", "opportunity", "policy", "fixed", "mid"):
            scores = {
                m: np.array([records[m, s][key] for s in range(start, start + 500)])
                for m in METHODS
            }
            for m, values in scores.items():
                meta = dict(
                    design=design, rho=rho, metric=key, method=m, draws=len(values)
                )
                estimate = fmean(values)
                se = stdev(values) / sqrt(len(values))
                points.append(dict(**meta, mean=estimate, se=se))
                if m == "p1":
                    continue
                diff = scores["p1"] - values
                delta = fmean(diff)
                se = stdev(diff) / sqrt(len(diff))
                radius = float(student.ppf(0.975, len(diff) - 1)) * se
                lower, upper = delta - radius, delta + radius
                require(
                    abs(np.mean(diff) - delta) < EPS
                    and abs(np.std(diff, ddof=1) / sqrt(500) - se) < EPS,
                    "aggregation",
                )
                contrasts.append(
                    dict(
                        **meta,
                        primary=int(
                            design == "correlated"
                            and m == "p0"
                            and key == "opportunity"
                        ),
                        p1=fmean(scores["p1"]),
                        other=estimate,
                        delta=delta,
                        se=se,
                        low=lower,
                        high=upper,
                        wins=int((diff < -EPS).sum()),
                        ties=int((abs(diff) <= EPS).sum()),
                        losses=int((diff > EPS).sum()),
                    )
                )
    return points, contrasts


def report(workers):
    from concurrent.futures import ProcessPoolExecutor

    samples = locked()
    methods, pairs, profiles, checks, pop = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for outcomes, action, features, audit, truth in pool.map(
            assess, samples, chunksize=5
        ):
            methods.extend(outcomes)
            pairs.extend(action)
            profiles.extend(features)
            checks.append(audit)
            pop.append(truth)
            if len(checks) % 200 == 0:
                print("Verified", len(checks), flush=True)
    points, contrasts = summary(methods)
    files = {
        "folds.csv": methods,
        "risks.csv": pairs,
        "profiles.csv": profiles,
        "checks.csv": checks,
        "summary.csv": points,
        "contrasts.csv": contrasts,
    }
    for name, rows in files.items():
        export(name, rows)
    np.save(OUT / "population.npy", np.array(pop), allow_pickle=False)
    (primary,) = [r for r in contrasts if r["primary"]]
    manifest = dict(
        plan=PLAN_HASH,
        lock=digest(OUT / "lock.json"),
        code={
            n: digest(CODE / n)
            for n in (
                "dispatch_sim.py",
                "segment.py",
                "cohort_mechanism.py",
                "dispatch_menu.py",
            )
        },
        outputs={n: digest(OUT / n) for n in [*files, "population.npy"]},
        rows={n: len(rows) for n, rows in files.items()},
        maximum_errors={
            name: float(max(r[name] for r in checks))
            for name in (
                "fit_error",
                "validation_error",
                "population_error",
                "menu_error",
                "opportunity_error",
                "decision_error",
            )
        },
        replay="Independent augmented least squares for all 256 fits per seed. Block covariance formula for population MSE. Feasibility inequalities for all opportunity switches. Both boundary values verified for each deployed policy interval.",
        population="Array in validation.jsonl order with axes seed, cohort and model. Each analytical utility is clipped after computing 1-MSE/2.875.",
        estimands="For each of the five action-risk matrices take the worst preceding withdrawal for each nominee, then the uniform mean over ties. Opportunity allows population reselection of models. Policy uses only the frozen switches.",
        stability="All groups and P1 nominations checked against the oscillation of action errors and twice the oscillation plus the tie tolerance.",
        intervals="Means of seed-level paired differences P1 minus the comparison method. Two-sided 95% Student t intervals with 499 degrees of freedom. Only the primary contrast was designated in advance.",
        primary=primary,
    )
    dump(OUT / "audit.json", manifest)
    print("Maximum errors", manifest["maximum_errors"])
    print("Primary", primary)
    print("P1 minus P0")
    for r in contrasts:
        if r["method"] == "p0" and r["metric"] in ("policy", "opportunity"):
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "report"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "lock":
        lock()
    else:
        report(args.workers)
