"""Post-review sensitivity to threshold MinPI's full-panel quota.

Run lock before report. The lock phase reads only validation inputs, previous
decisions and manifests. The report phase uses the fixed per-action scores in
analysis/dispatch. Neither phase alters any dispatch artifact.
"""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, median

import numpy as np

from cohort_study import EPS, N, PAIRS, digest, ranked, read, tables, write
from game import evaluate_game, exact_edges

ROOT = Path(__file__).resolve().parents[1] / "analysis"
SOURCE = ROOT / "dispatch"
OUT = ROOT / "review" / "quota"
PROTOCOL = "a2f40a0f2f4beafc7c525b1f24ed66eee079c09249b68dd92da199e63722ba05"
DISPATCH = "b2b668ad020590091ce8bce9271f94f381dab29e05ec4b79edd281f52eacb427"
ALPHAS = (0.80, 0.85, 0.90, 0.95, 0.975, 1.0)
DEFAULT = 0.95
REGIMES = ("pc", "random")
METRICS = ("policy", "fixed", "oracle")
EDGES = exact_edges(N)


def verified(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Unexpected digest for {path.name}")
    return read(path)


def selection(midpoint, alpha):
    """Evaluate Eq. (1) at a relative quota, including every boundary tie."""
    game = evaluate_game(dict(enumerate(midpoint)), EDGES, alpha, True)
    pi = [v["minpi"] for v in game["features"]]
    pairs = ranked(pi)
    # Independent check via the masks that remain after removing each bit.
    wins = [int(score >= alpha * midpoint[-1]) for score in midpoint]
    check = [
        min(wins[m] - wins[m ^ (1 << i)] for m in range(256) if m & (1 << i))
        for i in range(N)
    ]
    assert pi == check
    best = sum(sorted(check)[:2])
    expected = sorted(
        (1 << i) | (1 << j)
        for i, j in combinations(range(N), 2)
        if check[i] + check[j] == best
    )
    assert pairs == expected
    assert (pairs == PAIRS) == (len(set(pi)) == 1)
    return dict(alpha=alpha, quota=game["quota"], pi=pi, pairs=pairs)


def choice_lock(manifest):
    hashes = verified(SOURCE / "lock.json", manifest["lock.json"])
    assert len(hashes) == 50
    blocks = []
    for name, h in sorted(hashes.items()):
        assert h == manifest["decisions/" + name]
        plan = verified(SOURCE / "decisions" / name, h)
        assert plan["validation"] == manifest["validation/" + name]
        val = verified(SOURCE / "validation" / name, plan["validation"])
        assert (val["dataset"], val["fold"]) == (plan["dataset"], plan["fold"])
        assert name == f"{val['dataset']}-{val['fold']}.json"
        for regime in REGIMES:
            a, b = tables(val["regimes"][regime])
            mid = [(x + y) / 2 for x, y in zip(a, b, strict=True)]
            choices = [selection(mid, alpha) for alpha in ALPHAS]
            base = plan["regimes"][regime]["chosen"]
            assert choices[ALPHAS.index(DEFAULT)]["pairs"] == base["minpi"]
            assert base["uniform"] == PAIRS
            blocks.append(
                dict(
                    dataset=val["dataset"],
                    fold=val["fold"],
                    regime=regime,
                    validation=plan["validation"],
                    decision=h,
                    choices=choices,
                )
            )
    datasets = sorted({b["dataset"] for b in blocks})
    assert len(datasets) == 10
    assert {(b["dataset"], b["fold"], b["regime"]) for b in blocks} == set(
        product(datasets, range(5), REGIMES)
    )
    return dict(protocol=PROTOCOL, evidence=DISPATCH, panels=blocks)


def score_panel(panel, record):
    """Join locked choices to per-pair outcomes. Uniformity is about sets."""
    base = record["metrics"]
    table = record["by_mask"]
    assert sorted(map(int, table)) == PAIRS
    default = panel["choices"][ALPHAS.index(DEFAULT)]["pairs"]
    for choice in panel["choices"]:
        pairs = choice["pairs"]
        row = {k: panel[k] for k in ("dataset", "fold", "regime")}
        row.update(
            alpha=choice["alpha"],
            quota=choice["quota"],
            n_pairs=len(pairs),
            tied=int(len(pairs) > 1),
            all_28=int(pairs == PAIRS),
            changed=int(pairs != default),
            negative_groups=choice["pi"].count(-1),
        )
        for metric in METRICS:
            row[metric] = fmean(table[str(d)][metric] for d in pairs)
            uniform = fmean(table[str(d)][metric] for d in PAIRS)
            assert abs(uniform - base["uniform"][metric]) <= EPS
            for name in ("segment", "minpi", "uniform"):
                row[f"{name}_{metric}"] = base[name][metric]
            if choice["alpha"] == DEFAULT:
                assert abs(row[metric] - base["minpi"][metric]) <= EPS
        row["policy_equal_uniform"] = int(
            abs(row["policy"] - row["uniform_policy"]) <= EPS
        )
        assert row["all_28"] <= row["policy_equal_uniform"]
        yield row


def describe(rows):
    counts = [r["n_pairs"] for r in rows]
    summary = dict(
        panels=len(rows),
        tied=sum(r["tied"] for r in rows),
        tied_rate=fmean(r["tied"] for r in rows),
        mean_pairs=fmean(counts),
        median_pairs=median(counts),
        min_pairs=min(counts),
        max_pairs=max(counts),
        all_28=sum(r["all_28"] for r in rows),
        policy_equal_uniform=sum(r["policy_equal_uniform"] for r in rows),
        changed=sum(r["changed"] for r in rows),
    )
    for metric in METRICS:
        for prefix in ("", "segment_", "minpi_", "uniform_"):
            key = prefix + metric
            summary[key] = fmean(r[key] for r in rows)
    return summary


def aggregate(rows):
    tasks, summaries, contrasts = [], [], []
    names = sorted({r["dataset"] for r in rows})
    draws = np.random.default_rng(819228).integers(0, 10, (50000, 10))
    for regime, alpha in product(REGIMES, ALPHAS):
        block = [r for r in rows if r["regime"] == regime and r["alpha"] == alpha]
        assert len(block) == 50
        key = dict(regime=regime, alpha=alpha)
        group = []
        for dataset in names:
            fold = [r for r in block if r["dataset"] == dataset]
            assert len(fold) == 5
            task = dict(**key, dataset=dataset, **describe(fold))
            task["same_display"] = int(
                f"{1000 * task['policy']:.3f}" == f"{1000 * task['uniform_policy']:.3f}"
            )
            group.append(task)
        tasks.extend(group)
        summary = dict(**key, **describe(block))
        summary.update(
            tasks_all_28=sum(t["all_28"] == 5 for t in group),
            tasks_same_display=sum(t["same_display"] for t in group),
        )
        for metric in METRICS:
            for prefix in ("", "segment_", "minpi_", "uniform_"):
                col = prefix + metric
                value = fmean(t[col] for t in group)
                assert abs(value - summary[col]) <= EPS
                summary[col] = value
            for label, other, sign in [
                ("segment_minus_quota", "segment", -1),
                ("quota_minus_uniform", "uniform", 1),
                ("quota_minus_default", "minpi", 1),
            ]:
                diff = np.array(
                    [sign * (t[metric] - t[f"{other}_{metric}"]) for t in group]
                )
                boot = diff[draws].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                contrasts.append(
                    dict(
                        **key,
                        metric=metric,
                        contrast=label,
                        mean=fmean(diff),
                        median=median(diff),
                        se=boot.std(ddof=1),
                        lo95=lo,
                        hi95=hi,
                        wins=sum(diff < -EPS),
                        ties=sum(abs(diff) <= EPS),
                        losses=sum(diff > EPS),
                    )
                )
        summaries.append(summary)
    return tasks, summaries, contrasts


def save(name, rows):
    path = OUT / name
    with path.open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return digest(path)


def run(stage):
    if not __debug__ or digest(OUT / "PLAN.md") != PROTOCOL:
        raise ValueError("Enable assertions and use the frozen plan.")
    manifest = verified(SOURCE / "evidence.json", DISPATCH)
    lock = choice_lock(manifest)
    path = OUT / "lock.json"
    if stage == "lock" and not path.exists():
        write(path, lock)
    locked = read(path)
    if locked != lock:
        raise ValueError("Different validation choices, refusing to score.")
    print(
        "Validation choices checked", len(locked["panels"]) * len(ALPHAS), digest(path)
    )
    if stage == "lock":
        return
    rows = []
    for panel in locked["panels"]:
        name = f"outcomes/{panel['dataset']}-{panel['fold']}.json"
        outcome = verified(SOURCE / name, manifest[name])
        assert outcome["decision"] == panel["decision"]
        assert (outcome["dataset"], outcome["fold"]) == (
            panel["dataset"],
            panel["fold"],
        )
        rows.extend(score_panel(panel, outcome["regimes"][panel["regime"]]))
    tasks, summaries, contrasts = aggregate(rows)
    outputs = {
        "panels.csv": save("panels.csv", rows),
        "tasks.csv": save("tasks.csv", tasks),
        "summary.csv": save("summary.csv", summaries),
        "contrasts.csv": save("contrasts.csv", contrasts),
    }
    print("Archived actions and outcomes verified for all 100 panels at 95 percent.")
    print(
        "Audit",
        write(
            OUT / "audit.json",
            dict(
                protocol=PROTOCOL,
                dispatch=DISPATCH,
                lock=digest(path),
                panels=len(locked["panels"]),
                decisions=len(rows),
                outputs=outputs,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "report"))
    run(parser.parse_args().stage)
