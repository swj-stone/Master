"""Replay the four archived nomination rows and joint-decision checks.

All reported costs are unscaled. 'banzhaf' breaks initial ties, 'mean' nominates
over all groups by the mean over predecessors, and 'center' uses the midpoint.
'any_outside' counts panels rather than tasks. All ties are uniform.
"""

import json
from statistics import fmean

import numpy as np
import pandas as pd
from scipy.stats import t

import review_quota as quota
import review_ties as old

OUT = old.ANALYSIS / "nomination" / "archive"
RULES = dict(
    initial="p0",
    restricted="p0_p1",
    unrestricted="p1",
    mean="mean",
    banzhaf="p0_banzhaf",
    center="center",
    uniform="uniform",
)
PAIRED = (
    ("restricted", "initial"),
    ("unrestricted", "restricted"),
    ("unrestricted", "initial"),
    ("unrestricted", "mean"),
    ("banzhaf", "initial"),
)
DRAW = np.random.default_rng(819228).integers(0, 10, (50000, 10))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=old.EPS, rtol=0, equal_nan=False)


def read(path, *keys):
    data = pd.read_csv(path, float_precision="round_trip").set_index(list(keys))
    assert data.index.is_unique, path.name
    return data


def paired(x, level=0.95):
    """Paired t over independent seeds or paired bootstrap over the ten tasks."""
    n = len(x)
    if n == 500:
        se = np.std(x, ddof=1) / np.sqrt(n)
        low, high = t.interval(level, n - 1)
        low, high = np.mean(x) + se * np.array([low, high])
    else:
        assert n == 10
        boot = x[DRAW].mean(axis=1)
        se = boot.std(ddof=1)
        low, high = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return dict(
        delta=np.mean(x),
        se=se,
        low=low,
        high=high,
        wins=sum(x < -old.EPS),
        ties=sum(abs(x) <= old.EPS),
        losses=sum(x > old.EPS),
    )


def ablation(manifest):
    locked = old.nominations()
    assert locked == (old.DEST / "lock.json").read_bytes()
    tables, _ = old.evaluation_tables(manifest)
    means = read(old.DEST / "means.csv", "design", "metric")
    contrasts = read(old.DEST / "contrasts.csv", "design", "metric", "left", "right")
    tasks = read(old.DEST / "tasks.csv", "design", "task", "metric")
    rates = read(old.DEST / "outside.csv", "design")
    rows, comparisons, signs = [], [], []
    for g in ("correlated", "pc"):
        records = [r for r in json.loads(locked)["nominations"] if r["design"] == g]
        for metric, label in (("opportunity", "Rv"), ("policy", "L")):
            scored, outside = [], 0
            for row in records:
                task, choices = row["task"], row["choices"]
                risk = tables[g, task, row["fold"]]
                # For every predecessor h, compare the committed pair with its best partner.
                best = [
                    min(v[metric] for d, v in risk.items() if d & (1 << h))
                    for h in range(8)
                ]
                costs = [
                    max(
                        risk[(1 << i) | (1 << h)][metric] - best[h]
                        for h in range(8)
                        if h != i
                    )
                    for i in range(8)
                ]
                values = {
                    k: fmean(costs[i] for i in choices[m]) for k, m in RULES.items()
                }
                scored.append(dict(task=task, **values))
                outside += bool(set(choices["p1"]) - set(choices["p0"]))
            grouped = pd.DataFrame(scored).groupby("task", sort=True)
            assert grouped.size().eq(5 if g == "pc" else 1).all()
            units = grouped.mean()
            meta = dict(design=g, metric=label, units=len(units))
            assert len(units) == means.loc[(g, metric), "units"]
            assert outside == rates.loc[g, "any_outside"]
            values = units.mean().to_dict()
            for name, code in RULES.items():
                close(values[name], means.loc[(g, metric), code])
            rows.append(dict(**meta, **values, any_outside=outside))
            for left, right in PAIRED:
                diff = units[left] - units[right]
                stats = paired(diff.to_numpy())
                ref = contrasts.loc[g, metric, RULES[left], RULES[right]]
                close(list(stats.values()), ref[list(stats)])
                comparisons.append(dict(**meta, left=left, right=right, **stats))
                if g == "pc":
                    for task, x in diff.items():
                        frozen = tasks.loc[g, task, metric]
                        close(x, frozen[RULES[left]] - frozen[RULES[right]])
                        signs.append(
                            dict(
                                task=task,
                                metric=label,
                                left=left,
                                right=right,
                                delta=x,
                                sign=0 if abs(x) <= old.EPS else int(np.sign(x)),
                            )
                        )
    return dict(ablation=rows, contrasts=comparisons, tasks=signs)


def joint(manifest):
    """Use the same tied pairs and score each one separately on its locked menu."""
    lock = quota.choice_lock(manifest)
    assert lock == json.loads((quota.OUT / "lock.json").read_bytes())
    qref = read(quota.OUT / "summary.csv", "regime", "alpha")
    path = old.SRC / "panel_summary.csv"
    assert old.digest(path) == manifest[path.name]
    ref = read(path, "regime", "metric", "method")
    results, counts = [], []
    for panel in lock["panels"]:
        if panel["regime"] != "pc":
            continue
        name = f"{panel['dataset']}-{panel['fold']}.json"
        act = quota.verified(old.SRC / "decisions" / name, panel["decision"])
        out = quota.verified(old.SRC / "outcomes" / name, manifest["outcomes/" + name])
        table = out["regimes"]["pc"]["by_mask"]
        for method, pairs in act["regimes"]["pc"]["chosen"].items():
            loss = fmean(table[str(d)]["policy"] for d in pairs)
            results.append(dict(task=panel["dataset"], method=method, loss=loss))
        for choice in panel["choices"]:
            counts.append(dict(alpha=choice["alpha"], pairs=len(choice["pairs"])))
    recorded = pd.DataFrame(results).groupby(["task", "method"])
    assert len(recorded) == 110 and recorded.size().eq(5).all()
    by_task = recorded.loss.mean().unstack()
    comparisons, quotas = [], []
    for method, scores in by_task.items():
        row = ref.loc["pc", "policy", method]
        stats = paired((by_task.segment - scores).to_numpy(), 0.975)
        close(scores.mean(), row["mean"])
        close(
            list(stats.values()),
            row[["diff", "se", "lo975", "hi975", "wins", "ties", "losses"]],
        )
        comparisons.append(dict(method=method, mean=scores.mean(), **stats))
    for alpha, frame in pd.DataFrame(counts).groupby("alpha"):
        row = qref.loc["pc", alpha]
        stats = dict(
            panels=len(frame),
            tied=sum(frame.pairs > 1),
            all_28=sum(frame.pairs == 28),
            mean_pairs=frame.pairs.mean(),
        )
        close(list(stats.values()), row[list(stats)])
        quotas.append(dict(alpha=alpha, **stats))
    return dict(joint975=comparisons, quotas=quotas)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for archive checks")
    plan = OUT.parent / "PLAN.md"
    assert (
        old.digest(plan)
        == "a8456c51b0f9f30a08553a4c90835f7911a20ade493253f0cac08f47d182772e"
    )
    review = old.ANALYSIS / "review" / "evidence.json"
    assert (
        old.digest(review)
        == "37bc1fa6e63d366022a957aa0fb34e6d4166038de93910ea67bbd77fe80a5718"
    )
    for key, expected in json.loads(review.read_bytes()).items():
        assert old.digest(old.ANALYSIS.parent / key) == expected, key
    manifest = old.verify_plan()
    reports = {**ablation(manifest), **joint(manifest)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in reports.items():
        pd.DataFrame(records).to_csv(
            OUT / f"{name}.csv", index=False, lineterminator="\n"
        )
    print(
        "Replayed four archived nomination rows, 20 paired comparisons, "
        "11 joint rules and six quotas. All agree within 1e-12."
    )


if __name__ == "__main__":
    main()
