"""Predeclared independent simulation and descriptive replay with shared weights."""

import argparse
import json
from statistics import fmean

from anchor import clip
from fronts import hv
from regret_sim import VALIDATION, simulate
from report_regret import checked, evaluate
from run_regret import OUT, decide, write, EPS

BATCHES = {"independent": 742100, "substitutes": 742300}
NEW = OUT / "fresh"
PLANS = OUT / "segment_plans"


def prepare():
    for p in (NEW, OUT / "simulation", OUT / "fresh_base"):
        p.mkdir(exist_ok=True)
    for design, start in BATCHES.items():
        for seed in range(start, start + 200):
            name = f"{design}-{seed}.json"
            sample, errors = simulate(design, seed)
            assert max(errors) < 1e-11
            write(OUT / "simulation" / name, sample)
            write(NEW / name, {k: sample[k] for k in VALIDATION})
            write(OUT / "fresh_base" / name, decide(NEW / name, {}))
        print(design, flush=True)


def select():
    from segment import solve_segment

    PLANS.mkdir(exist_ok=True)
    old = json.loads((OUT / "lock.json").read_bytes())["plans"]
    hashes = {}
    for p in sorted((OUT / "fresh_base").glob("*.json")) + sorted(
        (OUT / "plans").glob("*.json")
    ):
        plan = checked(p, old[p.name]) if p.name in old else json.loads(p.read_bytes())
        val = checked(OUT / plan["source"] / p.name, plan["validation_sha256"])
        first, second = ([clip(u) for u in val[k]] for k in ("first", "second"))
        s = solve_segment(first, second)
        plan["chosen"]["segment"] = s["selected"]
        for d, t in s["witnesses"].items():
            assert 0 <= t <= 1
            table = {
                m: (1 - t) * a + t * b for m, (a, b) in enumerate(zip(first, second))
            }

            def area(mask):
                return hv({m: v for m, v in table.items() if not m & mask}, 8)

            assert (
                abs(max(area(mask) for mask in s["risks"]) - area(d) - s["risks"][d])
                < EPS
            )
            assert s["risks"][d] <= plan["risks"][str(d)] + EPS
        plan["segment"] = s
        hashes[p.name] = write(PLANS / p.name, plan)
    assert len(hashes) == 650
    write(OUT / "segment_lock.json", hashes)
    print("Locked", len(hashes))


def report():
    import pandas as pd

    locked = json.loads((OUT / "segment_lock.json").read_bytes())
    assert len(locked) == 650
    plans = {name: checked(PLANS / name, v) for name, v in locked.items()}
    preds = {}
    for row in pd.read_csv(OUT.parent / "all_metrics" / "predictions.csv").to_dict(
        "records"
    ):
        preds[row["dataset"], row["fold"], row["pair"]] = {
            k: v
            for k, v in row.items()
            if k not in ("dataset", "fold", "pair", "task") and pd.notna(v)
        }
    rows = []
    for name, plan in plans.items():
        results, _ = evaluate(name, plan, preds)
        scores = plan["segment"]["risks"]
        for row in results:
            ds = plan["chosen"][row["method"]]
            row["segment_risk"] = fmean(scores[str(d)] for d in ds)
            row["changed"] = int(sorted(ds) != plan["segment"]["selected"])
            row["inferior"] = int(row["segment_risk"] > plan["segment"]["value"] + EPS)
            row["batch"] = "fresh" if plan["source"] == "fresh" else "initial"
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "segment_folds.csv", index=False)
    units = (
        df.drop(columns="fold")
        .groupby(["batch", "study", "dataset", "method"], as_index=False)
        .mean(numeric_only=True)
    )
    units.to_csv(OUT / "segment_tasks.csv", index=False)
    macro = (
        units.drop(columns="dataset")
        .groupby(["batch", "study", "method"], as_index=False)
        .mean()
    )
    macro.loc[macro.study == "real", ["rmse", "mae"]] = float("nan")
    macro.to_csv(OUT / "segment_macro.csv", index=False)
    contrasts = []
    for study, g in df[df.batch == "fresh"].groupby("study"):
        for metric in ["regret", "segment_risk", "hv", "igd_plus", "r2"]:
            big = g.pivot(index="fold", columns="method", values=metric)
            assert len(big) == 200
            for m in big:
                diff = big.segment - big[m]
                loss = diff if metric not in ["hv", "r2"] else -diff
                contrasts.append(
                    dict(
                        study=study,
                        metric=metric,
                        other=m,
                        delta=diff.mean(),
                        se=diff.sem(),
                        q90=big[m].quantile(0.9),
                        wins=(loss < -EPS).sum(),
                        ties=(loss.abs() <= EPS).sum(),
                        losses=(loss > EPS).sum(),
                    )
                )
    pd.DataFrame(contrasts).to_csv(OUT / "segment_contrasts.csv", index=False)
    print(
        macro.query(
            "(batch=='fresh' or study=='real') and method in ['segment','coupled','joint','two_views','minpi']"
        )[
            [
                "study",
                "method",
                "regret",
                "box",
                "segment_risk",
                "hv",
                "igd_plus",
                "r2",
                "changed",
                "inferior",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "select", "report"))
    {"prepare": prepare, "select": select, "report": report}[
        parser.parse_args().stage
    ]()
