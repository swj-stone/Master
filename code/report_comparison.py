"""Aggregate paired runs, keeping dataset as the unit of generalization."""

from pathlib import Path
import json
from statistics import fmean
import numpy as np
import pandas as pd
from anchor import METHODS
from bench_data import DATASETS, EXTRA
from verify_extension import verify

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis" / "comparison"
CONTROLS = [
    "minpi",
    "plain",
    "no_penalty",
    "max_drop",
    "single_quota",
    "sfs",
    "f_score",
    "mi",
    "ridge_coef",
    "extra_trees",
]


def load_results():
    raw = []
    diagnostics = []
    for dataset in DATASETS:
        cohort = "additional" if dataset in EXTRA else "original"
        for fold in range(5):
            path = BASE / dataset / str(fold)
            p = json.loads((path / "plan.json").read_bytes())
            out = json.loads((path / "outcomes.json").read_bytes())
            a = p["anchor"]
            key = dict(cohort=cohort, dataset=dataset, fold=fold, n=p["n"])
            diagnostics.append(
                dict(
                    **key,
                    candidates=len(a["widths"]),
                    nonzero=sum(t > 0 for t in a["widths"].values()),
                    reranked=a["orders"]["anchor"] != a["orders"]["no_penalty"],
                    differs_max=a["orders"]["anchor"] != a["orders"]["max_drop"],
                )
            )
            for run, resp in zip(p["records"], out["records"], strict=True):
                for s, v in zip(run["searches"], resp["fronts"], strict=True):
                    # Discovery front masks increase in cardinality and discovery utility.
                    # Pick the highest discovery utility under each cardinality cap.
                    sparse = {}
                    for pct in (10, 25, 50):
                        cap = max(1, p["n"] * pct // 100)
                        pick = next(
                            m for m in reversed(s["front"]) if m.bit_count() <= cap
                        )
                        sparse[f"test_u_{pct}"] = v["scores"][str(pick)]
                        sparse[f"size_{pct}"] = pick.bit_count()
                    raw.append(
                        dict(
                            **key,
                            seed=run["seed"],
                            method=s["method"],
                            budget=p["budget"],
                            initial=s["initial"],
                            initial_hv=v["initial_hv"],
                            test_hv=v["test_hv"],
                            discovery_hv=s["discovery_hv"],
                            **sparse,
                        )
                    )
    return pd.DataFrame(raw), pd.DataFrame(diagnostics)


def summarize(raw):
    ids = ["cohort", "dataset", "fold", "method"]
    fold = (
        raw.drop(columns=["seed"]).groupby(ids, as_index=False).mean(numeric_only=True)
    )
    if len(fold) != 550 or len(raw) != 1650:
        raise ValueError("incomplete fold table")
    scores = fold.pivot(index=ids[:3], columns="method", values="test_hv")
    rows = []
    for dataset in DATASETS:
        s = scores.xs(dataset, level="dataset")
        for c in CONTROLS:
            diffs = s.anchor - s[c]
            rows.append(
                dict(
                    cohort=s.index[0][0],
                    dataset=dataset,
                    comparator=c,
                    delta=diffs.mean(),
                    min_fold=diffs.min(),
                    max_fold=diffs.max(),
                    wins=int((diffs > 1e-12).sum()),
                    ties=int((abs(diffs) <= 1e-12).sum()),
                )
            )
    pairs = pd.DataFrame(rows)
    stats = []
    for (group, control), df in pairs.groupby(["cohort", "comparator"]):
        loo = [df.loc[df.dataset != d, "delta"].mean() for d in df.dataset]
        diff = df.delta
        stats.append(
            dict(
                cohort=group,
                comparator=control,
                paired_delta=fmean(diff),
                median=np.median(diff),
                wins=sum(diff > 1e-12),
                ties=sum(abs(diff) <= 1e-12),
                losses=sum(diff < -1e-12),
                loo_low=min(loo),
                loo_high=max(loo),
            )
        )
    task = fold.groupby(["cohort", "dataset", "method"], as_index=False).mean(
        numeric_only=True
    )
    task = task.drop(columns="fold")
    macro = task.groupby(["cohort", "method"], as_index=False)[
        ["test_hv", "initial_hv"]
    ].mean()
    if set(task.method) != set(METHODS):
        raise ValueError("unexpected method")
    return dict(
        folds=fold,
        by_task=task,
        macro=macro,
        paired=pairs,
        comparisons=pd.DataFrame(stats),
    )


def main():
    audit = verify()
    raw, diagnostics = load_results()
    tables = summarize(raw)
    for name, frame in dict(runs=raw, mechanism=diagnostics, **tables).items():
        frame.to_csv(BASE / (name + ".csv"), index=False)
    (BASE / "verified.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        tables["macro"]
        .pivot(index="method", columns="cohort", values="test_hv")
        .to_string()
    )
    print(tables["comparisons"].to_string(index=False))
    print(
        tables["by_task"]
        .pivot(index="dataset", columns="method", values="test_hv")
        .to_string()
    )
    print(
        diagnostics.groupby("cohort")[
            ["nonzero", "candidates", "reranked", "differs_max"]
        ].sum()
    )


if __name__ == "__main__":
    main()
