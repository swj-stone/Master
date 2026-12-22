"""Join locked decisions to individual predictions and front scores."""

import json
from hashlib import sha256
from itertools import combinations, product
from math import hypot
from statistics import fmean

import numpy as np
import pandas as pd

from fronts import front, hv
from six_choices import BASE, OUT, EPS, N, FULL, LABELS


def clip(u):
    return min(1.0, max(0.0, u))


def igd_plus(reference, approximation, test):
    """Mean reference-to-set directed distance in (size/8, 1-clipped score)."""
    return fmean(
        min(
            hypot(
                max((a.bit_count() - r.bit_count()) / N, 0.0),
                max(clip(test[r]) - clip(test[a]), 0.0),
            )
            for a in approximation
        )
        for r in reference
    )


def components(p, o):
    t = {int(k): u for k, u in o["test"].items()}
    scores = {int(k): u for k, u in p["scores"].items()}
    assert set(t) == set(scores) == set(range(256))
    ref = front(t, N)
    base = p["base"]
    dc = hv(scores, N)
    th = hv(t, N)
    assert base == front(scores, N)
    rows = {}
    for pair, fr in [(0, base)] + [(r["pair"], r["front"]) for r in p["pairs"]]:
        keep = {s: u for s, u in scores.items() if not s & pair}
        assert fr == front(keep, N)
        fixed = hv({s: t[s] for s in fr}, N)
        best = hv({s: t[s] for s in keep}, N)
        disc = dc - hv(keep, N)
        rows[pair] = dict(
            fixed_hv=fixed,
            realized=o["base_hv"] - fixed,
            diagnostic=th - best,
            discovery=disc,
            igd_plus=igd_plus(ref, fr, t),
            identical=float(fr == base),
            zero_loss=float(disc <= EPS),
            front_size=len(fr),
            changed_test_utility=t[FULL ^ pair] - t[FULL],
        )
        if pair:
            for metric, known in o["losses"][str(pair)].items():
                assert abs(known - rows[pair][metric]) < EPS
    return rows


def jac(a, b):
    return len(a & b) / len(a | b) if a or b else float("nan")


def stability(choices):
    for dataset in dict.fromkeys(r["dataset"] for r in choices):
        selected = [c for c in choices if c["dataset"] == dataset]
        assert len(selected) == 5
        for m in LABELS:

            def masks(c):
                for d in c["selected"][m]:
                    yield {name for i, name in enumerate(c["labels"]) if d & (1 << i)}

            for a, b in combinations(selected, 2):
                u, v = set(a["labels"]), set(b["labels"])
                pairs = list(product(masks(a), masks(b)))
                yield dict(
                    dataset=dataset,
                    method=m,
                    fold_a=a["fold"],
                    fold_b=b["fold"],
                    jaccard=fmean(jac(u - x, v - y) for x, y in pairs),
                    removed_jaccard=fmean(jac(x, y) for x, y in pairs),
                    panel_jaccard=jac(u, v),
                )


def average(items):
    return {k: fmean(r[k] for r in items) for k in items[0]}


def main():
    choices = json.loads((OUT / "choices.json").read_bytes())
    h = sha256((OUT / "orders.json").read_bytes()).hexdigest()
    pred = pd.read_csv(OUT / "predictions.csv")
    assert len(pred) == 1450 and not pred.duplicated(["dataset", "fold", "pair"]).any()
    foldrows = []
    for c in choices:
        name, f = c["dataset"], c["fold"]
        root = BASE / name / str(f)
        source = (root / "plan.json").read_bytes()
        p, o = json.loads(source), json.loads((root / "outcomes.json").read_bytes())
        assert (
            h == c["orders_sha256"]
            and sha256(source).hexdigest() == o["plan_sha256"] == c["plan_sha256"]
        )
        grp = pred[(pred.dataset == name) & (pred.fold == f)]
        assert len(grp) == 29 and grp.task.nunique() == 1
        task = grp.task.iloc[0]
        pr = (
            grp.drop(columns=["dataset", "fold", "task"])
            .set_index("pair")
            .to_dict("index")
        )
        comp = components(p, o)
        assert set(comp) == set(pr)
        for d, r in pr.items():
            actual = r["r2" if task == "regression" else "auc"]
            assert abs(actual - o["test"][str(FULL ^ d)]) <= EPS
        for m, ds in c["selected"].items():
            final = average([dict(**pr[d], **comp[d]) for d in ds])
            # The two target scales have incompatible units.
            if task == "regression":
                final["rmse_ratio"] = final["rmse"] / pr[0]["rmse"]
                final["mae_ratio"] = final["mae"] / pr[0]["mae"]
            final["utility_breach"] = fmean(
                comp[d]["changed_test_utility"]
                < (-0.01 if task == "regression" else -0.005)
                for d in ds
            )
            foldrows.append(
                dict(
                    dataset=name,
                    fold=f,
                    task=task,
                    method=m,
                    ties=len(ds),
                    retained=(8 if m == "full" else 6),
                    **final,
                )
            )
    folds = pd.DataFrame(foldrows)
    assert len(folds) == 1100
    stab = pd.DataFrame(stability(choices))
    keys = ["dataset", "method"]
    stats = stab.drop(columns=["fold_a", "fold_b"]).groupby(keys, sort=False).mean()
    by = (
        folds.drop(columns="fold")
        .groupby(keys, sort=False)
        .mean(numeric_only=True)
        .join(stats)
    )
    macro = (
        by.drop(columns=["rmse", "mae", "changed_test_utility"])
        .groupby(level="method", sort=False)
        .mean()
    )
    for name in ["abalone", "diabetes"]:
        for col in ("rmse", "mae", "r2"):
            macro[name + "_" + col] = by.xs(name)[col]
    for col, expected in (("auc", 8), ("positive_f1", 5), ("r2", 2), ("fixed_hv", 10)):
        assert (by[col].groupby(level="method").count() == expected).all()
    prior = pd.read_csv(BASE / "macro.csv").set_index("method")
    validate = prior[
        ["realized", "diagnostic", "discovery", "ties", "identical", "zero_loss"]
    ]
    diff = (
        (macro.loc[validate.index, validate.columns] - validate).abs().to_numpy().max()
    )
    assert diff < 1e-12
    matched = []
    for field in [
        "auc",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "r2",
        "rmse",
        "mae",
        "fixed_hv",
        "realized",
        "diagnostic",
        "igd_plus",
        "jaccard",
    ]:
        sign = (
            -1 if field in ("rmse", "mae", "realized", "diagnostic", "igd_plus") else 1
        )
        table = by[field].unstack().dropna(how="all")
        assert not table.isna().any().any()
        for other in LABELS:
            if other == "bound":
                continue
            delta = (table["bound"] - table[other]) * sign
            matched.append(
                dict(
                    metric=field,
                    comparator=other,
                    tasks=len(delta),
                    wins=int((delta > EPS).sum()),
                    ties=int((delta.abs() <= EPS).sum()),
                    losses=int((delta < -EPS).sum()),
                    signed_mean_gain=delta.mean()
                    if field not in ("rmse", "mae")
                    else np.nan,
                )
            )
    for name, df in (
        ("folds", folds),
        ("by_task", by.reset_index()),
        ("macro", macro.reset_index()),
        ("stability", stab),
        ("contrasts", pd.DataFrame(matched)),
    ):
        df.to_csv(OUT / f"{name}.csv", index=False)
    assert np.allclose(macro["recall"], macro["balanced_accuracy"])
    print("Max discrepancy versus prior macro", diff)
    print(
        macro[
            [
                "auc",
                "accuracy",
                "f1",
                "r2",
                "realized",
                "diagnostic",
                "igd_plus",
                "jaccard",
            ]
        ]
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    main()
