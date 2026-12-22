"""Aggregate the locked pair decisions and produce the paper tables."""

import hashlib
import json
from statistics import fmean, median

from run_index import DATASETS, EPS, METHODS, OUT, ROOT
import pandas as pd

NAMES = (
    "Random",
    r"Original MinPI ($.95$)",
    r"All-edge width $-h_i$",
    "Minimum raw marginal",
    "Shapley",
    "Banzhaf",
    "Leave-one-out",
    r"Order zero $I^{(0)}$",
    r"Order one $I^{(1)}$",
    r"Ordered bound $C_{ih}$",
    r"Direct pair loss $\ell(\{i,h\})$",
)
PAPER = ROOT / "paper"


def read_rows():
    for dataset in DATASETS:
        for fold in range(5):
            root = OUT / dataset / str(fold)
            raw = (root / "plan.json").read_bytes()
            p = json.loads(raw)
            o = json.loads((root / "outcomes.json").read_bytes())
            assert hashlib.sha256(raw).hexdigest() == o["plan_sha256"]
            assert p["dataset"] == dataset and p["fold"] == fold
            yield dict(dataset=dataset, fold=fold), p, o


def fmt(x):
    return f"{1000 * x:.3f}" if abs(x) >= 5.0e-7 else "0.000"


def main():
    rows, pairs, features = [], [], []
    for key, p, o in read_rows():
        for item in p["pairs"]:
            pairs.append(
                dict(
                    **key,
                    **{k: v for k, v in item.items() if k != "front"},
                    **o["losses"][str(item["pair"])],
                )
            )
        for f, label in zip(p["features"], p["labels"], strict=True):
            features.append(dict(**key, group=label, **f))
        lookup = {pair["pair"]: pair for pair in p["pairs"]}
        for m in METHODS:
            selected = p["selected"][m]
            rows.append(
                dict(
                    **key,
                    method=m,
                    **o["metrics"][m],
                    identical=fmean(lookup[d]["front"] == p["base"] for d in selected),
                    zero_loss=fmean(lookup[d]["joint"] <= EPS for d in selected),
                    fixed_tie=o["losses"][str(min(selected))]["realized"],
                    worst_tie=max(o["losses"][str(d)]["realized"] for d in selected),
                    best_tie=min(o["losses"][str(d)]["realized"] for d in selected),
                )
            )
    folds = pd.DataFrame(rows)
    by = folds.drop(columns="fold").groupby(["dataset", "method"], sort=False).mean()
    macro = by.groupby(level="method", sort=False).mean()
    a = pd.DataFrame(pairs)
    b = pd.DataFrame(features)
    for name, df in (
        ("folds", folds),
        ("by_task", by.reset_index()),
        ("macro", macro.reset_index()),
        ("pairs", a),
        ("features", b),
    ):
        df.to_csv(OUT / f"{name}.csv", index=False)
    control = {}
    for metric in ("realized", "diagnostic", "discovery", "fixed_tie"):
        task = by[metric].unstack()
        for ref in METHODS:
            if ref == "bound":
                continue
            gap = task[ref] - task["bound"]
            loo = [(gap.sum() - x) / (len(gap) - 1) for x in gap]
            control[metric, ref] = dict(
                mean=gap.mean(),
                median=median(gap),
                wins=int((gap > EPS).sum()),
                ties=int((gap.abs() <= EPS).sum()),
                losses=int((gap < -EPS).sum()),
                omit_low=min(loo),
                omit_high=max(loo),
            )
    paired = pd.DataFrame.from_dict(control, orient="index")
    paired.index.names = ["metric", "reference"]
    paired.to_csv(OUT / "contrasts.csv")
    summary = dict(
        pairs=len(a),
        both_singletons_zero=int((a.lower <= EPS).sum()),
        hidden_pair_loss=int(((a.lower <= EPS) & (a.joint > EPS)).sum()),
        positive_interaction=int((a.interaction > EPS).sum()),
        negative_interaction=int((a.interaction < -EPS).sum()),
        upper_tight=int(((a.bound - a.joint).abs() <= EPS).sum()),
        bound_zero=int((a.bound <= EPS).sum()),
        joint_zero=int((a.joint <= EPS).sum()),
        mean_slack=(a.bound - a.joint).mean(),
        max_slack=(a.bound - a.joint).max(),
        zero_first=int((b.order0 <= EPS).sum()),
        revealed=int(((b.order0 <= EPS) & (b.order1 > EPS)).sum()),
        affected=int((b.order1 > b.order0 + EPS).sum()),
        features=len(b),
    )
    (OUT / "diagnostics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = []
    for m, label in zip(METHODS, NAMES, strict=True):
        r = macro.loc[m]
        if m in ("order0", "joint"):
            lines.append(r"\midrule")
        lines.append(
            " & ".join(
                (
                    label,
                    f"{r.ties:.2f}",
                    fmt(r.discovery),
                    fmt(r.realized),
                    fmt(r.diagnostic),
                    f"{100 * r.identical:.1f}",
                )
            )
            + r" \\"
        )
    (PAPER / "pair-rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(macro.round(7).to_string())
    print(paired.loc["realized"].round(7).to_string())
    print(summary)


if __name__ == "__main__":
    main()
