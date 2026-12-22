"""Evaluate the descriptive grid, keeping the old continuous maxima."""

import numpy as np
import pandas as pd
from dispatch_study import ROOT, read, digest

OUT = ROOT.parent / "nomination"


def workload(p):
    """Average each fixed workload using the same frozen actions and predictors as Table 1."""
    from segment import _layout

    pairs, masks, starts, w = _layout(8, 2)
    values = []
    for file in sorted((ROOT / "decisions").glob("*.json")):
        record = read(file)
        plan = record["regimes"]["pc"]
        data = read(ROOT / "external" / file.name)["regimes"]["pc"]
        a, b = map(np.asarray, (data["first"], data["second"]))
        for j in range(201):
            # Keep the same budget model until the next exact rational switch.
            v = ((200 - j) * a + j * b) / 200
            levels = np.maximum.reduceat(v[masks], starts, axis=1)
            bench = (np.maximum.accumulate(levels, axis=1) @ w).max()
            for m in ["segment", "joint", "banzhaf"]:
                losses = []
                for d in plan["chosen"][m]:
                    menu = plan["menus"][str(d)]
                    win = next(ids for x, y, ids in reversed(menu) if x * 200 <= j * y)
                    losses.append(bench - v[win] @ w)
                values.append(
                    (record["dataset"], record["fold"], m, j / 200, np.mean(losses))
                )
    x = pd.DataFrame(values, columns=["task", "fold", "method", "share", "regret"])
    assert x.task.nunique() == 10 and x.groupby("task").fold.nunique().eq(5).all()
    original = pd.read_csv(ROOT / "panels.csv").query("regime == 'pc'")
    merged = x.merge(
        original,
        left_on=["task", "fold", "method"],
        right_on=["dataset", "fold", "method"],
        validate="many_to_one",
        how="left",
    )
    if (
        not (merged.regret <= merged.policy + 1e-12).all()
        or merged.regret.min() < -1e-12
    ):
        raise ValueError("Grid loss outside the continuous bounds")
    y = (
        x.groupby(["task", "method", "share"])
        .regret.mean()
        .groupby(["method", "share"])
        .mean()
        .unstack()
    )
    for method, row in y.iterrows():
        for t, key in [(0, "start"), (0.5, "mid"), (1, "end")]:
            np.testing.assert_allclose(
                row[t], p.loc["pc", key, method]["mean"], atol=1e-12, rtol=0
            )
    return y.T


if __name__ == "__main__":
    if (
        digest(OUT / "SHARES.md")
        != "a0987f6d929e1d5f1ecf9142462f3fcdd4eb52c8f889130616c58f3c2eb5932c"
    ):
        raise ValueError("Unexpected grid plan")
    p = pd.read_csv(ROOT / "panel_summary.csv").set_index(
        ["regime", "metric", "method"]
    )
    y = workload(p)
    print(y.iloc[::50])
    y.to_csv(OUT / "shares.csv", lineterminator="\n")
