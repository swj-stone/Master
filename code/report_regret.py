"""Stage 2. Check the locked decisions, then score them without reselection."""

from hashlib import sha256
import json
from statistics import fmean

import pandas as pd
from anchor import clip
from compare_six import igd_plus
from fronts import front, hv
from run_regret import OUT, EPS, intervals


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Stale input {path}")
    return json.loads(raw)


def evaluate(name, plan, preds):
    dataset, fold, task = (plan[k] for k in ("dataset", "fold", "task"))
    val = checked(OUT / plan["source"] / name, plan["validation_sha256"])
    original = plan["source"] == "real"
    if original:
        data = json.loads(
            (OUT.parent / "index" / dataset / str(fold) / "outcomes.json").read_bytes()
        )
        assert data["plan_sha256"] == val["plan_sha256"]
        test = {int(s): u for s, u in data["test"].items()}
    else:
        data = json.loads((OUT / "simulation" / name).read_bytes())
        assert all(data[k] == v for k, v in val.items())
        test = dict(enumerate(data["population"]))
    box = intervals(val)
    center = {s: fmean(v) for s, v in box.items()}
    ref = front(test, 8)
    assert set(box) == set(test) == set(range(256))
    delta = max(
        max(lo - clip(test[s]), clip(test[s]) - hi, 0) for s, (lo, hi) in box.items()
    )
    ids = dict(
        dataset=dataset, fold=fold, task=task, study="real" if original else dataset
    )
    scores = {}
    for d in plan["chosen"]["random"]:
        frozen = front({s: u for s, u in center.items() if not s & d}, 8)
        fixed = hv({s: test[s] for s in frozen}, 8)
        best = hv({s: u for s, u in test.items() if not s & d}, 8)
        assert fixed <= best + EPS
        perf = preds[dataset, fold, d] if original else {"r2": test[255 ^ d]}
        assert abs(perf.get("r2", perf.get("auc")) - test[255 ^ d]) < EPS
        scores[d] = dict(
            box=plan["risks"][str(d)],
            upper=plan["relaxed"][str(d)],
            attained=best,
            hv=fixed,
            igd_plus=igd_plus(ref, frozen, test),
            front_size=len(frozen),
            **perf,
        )
    best = max(v["attained"] for v in scores.values())
    for row in scores.values():
        row["regret"] = best - row["attained"]
        row["exceed"] = float(row["regret"] > row["box"] + EPS)
        assert row["regret"] <= row["box"] + 1.95 * delta + EPS
    rows = []
    for method, ds in plan["chosen"].items():
        assert ds and len(set(ds)) == len(ds)
        vals = {k: fmean(scores[d][k] for d in ds) for k in scores[ds[0]]}
        rows.append(dict(**ids, method=method, **vals, ties=len(ds), delta=delta))
    audit = dict(
        **ids,
        **{
            k: plan[k]
            for k in ("strict", "maxdiff", "calls", "total", "err", "excess", "value")
        },
        changed=int(plan["selected"] != plan["relaxed_selected"]),
        inferior=int(plan["excess"] > EPS),
        delta=delta,
        inside=int(delta <= EPS),
    )
    return rows, audit


def main():
    lock = json.loads((OUT / "lock.json").read_bytes())
    assert len(lock["plans"]) == 250
    checked(OUT.parent / "all_metrics" / "orders.json", lock["orders"])
    plans = {
        name: checked(OUT / "plans" / name, digest)
        for name, digest in lock["plans"].items()
    }
    preds = {}
    for row in pd.read_csv(OUT.parent / "all_metrics" / "predictions.csv").to_dict(
        "records"
    ):
        preds[row["dataset"], row["fold"], row["pair"]] = {
            k: v
            for k, v in row.items()
            if k not in ("dataset", "fold", "pair", "task") and pd.notna(v)
        }
    rows, checks = [], []
    for name, plan in plans.items():
        vals, check = evaluate(name, plan, preds)
        rows.extend(vals)
        checks.append(check)

    def save(frame, stem):
        frame.to_csv(OUT / (stem + ".csv"), index=False)

    save(pd.DataFrame(checks), "checks")
    folds = pd.DataFrame(rows)
    save(folds, "folds")
    tasks = (
        folds.drop(columns="fold")
        .groupby(["study", "dataset", "method"], as_index=False)
        .mean(numeric_only=True)
    )
    save(tasks, "by_task")
    macro = (
        tasks.drop(columns="dataset")
        .groupby(["study", "method"], as_index=False)
        .mean()
    )
    macro.loc[macro.study == "real", ["rmse", "mae"]] = float("nan")
    save(macro, "macro")
    comps = []
    for study, df in folds.groupby("study"):
        units = tasks[tasks.study == "real"] if study == "real" else df
        for metric in ("regret", "hv", "box", "igd_plus"):
            big = units.pivot(
                index="dataset" if study == "real" else "fold",
                columns="method",
                values=metric,
            )
            for m in big:
                diff = big.coupled - big[m]
                loss = diff if metric != "hv" else -diff
                comps.append(
                    dict(
                        study=study,
                        metric=metric,
                        other=m,
                        delta=diff.mean(),
                        se=diff.sem() if study != "real" else None,
                        q90=big[m].quantile(0.9),
                        wins=(loss < -EPS).sum(),
                        ties=(loss.abs() <= EPS).sum(),
                        losses=(loss > EPS).sum(),
                    )
                )
    save(pd.DataFrame(comps), "contrasts")
    print(len(folds), "policy evaluations")
    print(
        macro[
            macro.method.isin(
                [
                    "minpi",
                    "coupled",
                    "joint",
                    "relaxed",
                    "two_views",
                    "maximin",
                    "best6",
                ]
            )
        ][
            [
                "study",
                "method",
                "box",
                "regret",
                "hv",
                "igd_plus",
                "auc",
                "r2",
                "exceed",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
