"""Recover a known linear support and its rankings. Run from Icomp with -B."""

import csv
import json
import math
from itertools import combinations
from statistics import fmean

# Import first to set the single-thread limits in run.py before loading NumPy.
from run import ROOT
import numpy as np
import scipy
import sklearn
from scipy.stats import kendalltau, spearmanr
from sklearn.preprocessing import StandardScaler

from anchor import FILTERS, VARIANTS
from extra_six import extra_orders
from run_index import EPS, METHODS, N, plan_for
from utility import Utility

OUT = ROOT / "analysis" / "all_metrics"
FULL = (1 << N) - 1
PAIRS = list(combinations(range(N), 2))
MASKS = [(1 << i) | (1 << j) for i, j in PAIRS]
GROUPS = [[i] for i in range(N)]
ALL = (*METHODS, *FILTERS, "sfs", *VARIANTS, "best6")
DESIGNS = {"independent": 0.0, "ar1": 0.7}
SEED = 20261220
REPEATS = 30
ROWS = 512
# Use integer tenths for the truth rankings to preserve equal squared sums.
TENTHS = np.array([10, -8, 6, -4, 2, -1, 0, 0])
RECOVERY = ("precision", "recall", "f1", "deletion_f1", "exact_recovery", "ties")
RANKS = ("spearman", "kendall_tau_b", "pair_spearman", "pair_kendall_tau_b")


def generate(rho, seed):
    """Permute effects across fixed columns independently of the Gaussian rows."""
    rng = np.random.default_rng(seed)
    truth = rng.permutation(TENTHS)
    x = rng.standard_normal((2 * ROWS, N))
    for j in range(1, N):
        x[:, j] = rho * x[:, j - 1] + math.sqrt(1 - rho**2) * x[:, j]
    y = x @ (truth / 10) + rng.standard_normal(2 * ROWS)
    normalized = StandardScaler().fit(x[:ROWS]).transform(x)
    ids = np.arange(2 * ROWS)
    parts = {
        "fit": (normalized[:ROWS], y[:ROWS], ids[:ROWS]),
        "discovery": (normalized[ROWS:], y[ROWS:], ids[ROWS:]),
    }
    return truth, parts


def rankings(parts, scores):
    plan = plan_for(scores)
    if [row["pair"] for row in plan["pairs"]] != MASKS:
        raise ValueError("unexpected pair ordering")
    individual = {
        m: [row[m] for row in plan["features"]]
        for m in METHODS
        if m not in {"bound", "joint", "random"}
    }
    costs = {m: [row[m] for row in plan["pairs"]] for m in METHODS}
    x, y, _ = parts["fit"]
    raw = {}
    orders = extra_orders(x, y, GROUPS, "regression", scores, raw=raw)
    if set(raw) != set(FILTERS):
        raise ValueError("missing fit scores")
    for method, order in orders.items():
        # Highest score for the first group. The cheapest deletion leaves the
        # first six groups in the returned order, including its tie rule.
        priority = [N - order.index(i) for i in range(N)]
        individual[method] = list(map(float, raw.get(method, priority)))
        costs[method] = [priority[i] + priority[j] for i, j in PAIRS]
    costs["best6"] = [-scores[FULL ^ d] for d in MASKS]
    if set(costs) != set(ALL) or len(costs) != 21:
        raise ValueError("expected 21 methods")
    choices = {}
    for method, values in costs.items():
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite costs for {method}")
        best = min(values)
        tied = [d for d, cost in zip(MASKS, values, strict=True) if cost <= best + EPS]
        if method in METHODS and tied != plan["selected"][method]:
            raise ValueError(f"{method} differs from plan_for")
        if method in orders and tied != [sum(1 << i for i in orders[method][6:])]:
            raise ValueError(f"{method} differs from top six")
        choices[method] = tied
    return individual, costs, choices


def correlations(scores, truth):
    if scores is None:
        return None, None
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite ranking scores")
    if min(scores) == max(scores):
        return None, None
    return (
        float(spearmanr(scores, truth).statistic),
        float(kendalltau(scores, truth, variant="b").statistic),
    )


def recovery(removed, support):
    """Expected recovery under uniform selection among tied deletion pairs."""
    if support.bit_count() != 6 or any(d.bit_count() != 2 for d in removed):
        raise ValueError("expected six relevant and two deleted features")
    hits = [(support & (FULL ^ d)).bit_count() for d in removed]
    kept = fmean(hits) / 6
    deleted = fmean((d & (FULL ^ support)).bit_count() for d in removed) / 2
    exact = fmean(h == 6 for h in hits)
    # With equal true and selected set sizes, precision, recall and F1 coincide.
    return dict(
        precision=kept,
        recall=kept,
        f1=kept,
        deletion_f1=deleted,
        exact_recovery=exact,
        ties=len(removed),
    )


def replicate(design, seed):
    truth, parts = generate(DESIGNS[design], seed)
    model = Utility(parts, GROUPS, "regression", "ridge")
    scores = {s: model.score("discovery", s) for s in range(FULL + 1)}
    if scores[FULL] <= 0:
        raise ValueError(f"nonpositive full R2 for {design}, seed {seed}")
    individual, costs, choices = rankings(parts, scores)
    support = sum(1 << i for i, value in enumerate(truth) if value)
    pair_truth = [int(truth[i] ** 2 + truth[j] ** 2) for i, j in PAIRS]
    rows = []
    for m in ALL:
        rho, tau = correlations(individual.get(m), abs(truth))
        prho, ptau = correlations(costs[m], pair_truth)
        metrics = recovery(choices[m], support)
        if m == "random" and (
            metrics["f1"] != 0.75
            or metrics["deletion_f1"] != 0.25
            or metrics["exact_recovery"] != 1 / 28
        ):
            raise ArithmeticError("incorrect uniform-pair expectation")
        rows.append(
            dict(
                design=design,
                seed=seed,
                method=m,
                support=support,
                full_r2=scores[FULL],
                **metrics,
                spearman=rho,
                kendall_tau_b=tau,
                pair_spearman=prho,
                pair_kendall_tau_b=ptau,
                individual_valid=int(rho is not None),
                pair_valid=int(prho is not None),
            )
        )
    audit = dict(
        design=design,
        seed=seed,
        beta=(truth / 10).tolist(),
        support=support,
        discovery_r2=list(scores.values()),
        feature_scores=individual,
        pair_costs=costs,
        selected_deletions=choices,
    )
    return rows, audit


def aggregate(rows):
    summary = []
    for design in (*DESIGNS, "overall"):
        for method in ALL:
            sample = [
                r
                for r in rows
                if r["method"] == method and design in {"overall", r["design"]}
            ]
            if len({r["seed"] for r in sample}) != (
                len(DESIGNS) * REPEATS if design == "overall" else REPEATS
            ):
                raise ValueError("incomplete simulation")
            row = dict(design=design, method=method, seeds=len(sample))
            for key in (*RECOVERY, *RANKS, "individual_valid", "pair_valid"):
                values = [r[key] for r in sample if r[key] is not None]
                row[key] = fmean(values) if values else None
            summary.append(row)
    return summary


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(summary, minimum):
    lines = [
        "# Known-support recovery in linear regression",
        "",
        "The comparison measures recovery of six nonzero coefficients among eight "
        "features under two specified Gaussian designs. It makes no claim about "
        "ground-truth support on real data.",
        "",
        f"Each replicate draws {ROWS} fit rows and {ROWS} distinct discovery rows. "
        "The columns have mean zero and unit variance in the population. The first "
        "design has independent columns. In the second, columns i and j have "
        "correlation 0.7^|i−j|. Each replicate randomly assigns the coefficients "
        "(1, −0.8, 0.6, −0.4, 0.2, −0.1, 0, 0) to columns before drawing the rows. "
        "The response is their linear combination plus independent standard normal "
        "noise. Zero coefficients can be marginally predictive under correlation.",
        "",
        f"NumPy default_rng uses seeds {SEED}–{SEED + REPEATS - 1} for independent "
        f"columns and {SEED + REPEATS}–{SEED + 2 * REPEATS - 1} for AR(1). "
        "Standardization uses fit rows only. Ridge uses unit penalty and an "
        "unpenalized intercept. Each of 256 subsets is evaluated by discovery R². "
        "Fit ranking procedures use seed 731. The relative quota is 95% of "
        f"full-model discovery R². Its minimum full-model R² is {minimum:.6f}. "
        "All 60 seeds are included.",
        "",
        "All methods keep six groups. The 11 archive methods use plan_for. "
        "The nine extra orders keep the first six, with feature index breaking "
        "ordering ties. Their deletion cost sums the two priorities from 8 for "
        "the first group to 1 for the last. best6 uses negative discovery R² "
        "of the retained six. Metrics average uniformly over deletion pairs "
        f"within {EPS:g} of the minimum cost and then equally across seeds.",
        "",
        "Precision, recall and F1 each equal the fraction of six signals kept. "
        "Deletion F1 equals the fraction of the two zero coefficients removed. "
        "Exact recovery requires both zeros removed. Uniform random deletion has "
        "expected retained F1 0.75, deletion F1 0.25 and exact recovery 1/28.",
        "",
        "Feature rankings compare raw scores with absolute coefficients. "
        "SFS and the four anchor variants use their selection order. "
        "Random, bound, joint and best6 lack an individual ranking. Pair rankings "
        "compare the 28 deletion costs with the sum of squared omitted coefficients. "
        "This target describes coefficient magnitude. Under correlation it need "
        "not equal the loss of predictive performance after refitting. Spearman "
        "uses average ranks for ties and Kendall uses tau-b. A dash or blank "
        "denotes an unavailable or constant ranking. Correlations average only "
        "over seeds with defined rankings. Valid columns give the fraction used.",
        "",
        "The CSVs contain seed-level results and macro means. synthetic.json gives "
        "the score tables in ascending mask order, feature scores, pair costs and "
        "all tied deletion masks. Bit zero denotes the first column.",
    ]
    for design in (*DESIGNS, "overall"):
        lines.extend(
            [
                "",
                f"## {design}",
                "",
                "| Method | Kept F1 | Deletion F1 | Exact | Feature ρ | Feature τ-b | "
                "Valid | Pair ρ | Pair τ-b | Valid |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary:
            if row["design"] != design:
                continue
            fields = [
                "f1",
                "deletion_f1",
                "exact_recovery",
                "spearman",
                "kendall_tau_b",
                "individual_valid",
                "pair_spearman",
                "pair_kendall_tau_b",
                "pair_valid",
            ]
            cells = [f"{row[k]:.4f}" if row[k] is not None else "—" for k in fields]
            lines.append("| " + " | ".join([row["method"], *cells]) + " |")
    (OUT / "synthetic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    rows, audit = [], []
    for idx, design in enumerate(DESIGNS):
        for rep in range(REPEATS):
            sample, record = replicate(design, SEED + idx * REPEATS + rep)
            rows.extend(sample)
            audit.append(record)
        print(f"Completed {design} with {REPEATS} seeds", flush=True)
    summary = aggregate(rows)
    minimum = min(r["full_r2"] for r in rows)
    meta = dict(
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        fit_rows=ROWS,
        discovery_rows=ROWS,
        ar1_rho=DESIGNS,
        pair_masks=MASKS,
        tie_tolerance=EPS,
        min_full_r2=minimum,
        replicates=audit,
    )
    serialized = json.dumps(meta, allow_nan=False, separators=(",", ":"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synthetic.json").write_text(serialized + "\n", encoding="utf-8")
    write_csv("synthetic_seeds.csv", rows)
    write_csv("synthetic_summary.csv", summary)
    report(summary, minimum)
    print(f"{len(rows)} seed-method rows, minimum full R2 {minimum:.6f}")


if __name__ == "__main__":
    main()
