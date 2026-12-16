"""Exploratory width comparison, restricted to the original 405 configurations."""

import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from research.final_check.selector import select
from research.selective_peer.benchmark import inputs
from research.residual_peer.selector import select_unadjusted


def run():
    archive = Path(__file__).parents[1] / "group_peer/evidence/paired.csv"
    raw = pd.read_csv(archive, keep_default_na=False)
    u = raw[raw.arm == "unadjusted"].set_index("case_id")
    rows = []
    for case, i, panel in inputs(set(range(405))):
        x = case.selection_X()
        kw = dict(task=case.task, seed=case.seed)
        c, _ = select_unadjusted(x, case.y, **kw)
        assert len(c) == u.at[i, "k"]
        memo = {tuple(c): u.at[i, "score"]}
        row = {"i": i}
        for name, b, d in [
            ("raw", 0.0, 1.0),
            ("discount", 1.0, 1.0),
            ("discount15", 1.0, 1.5),
        ]:
            cols, meta = select(x, case.y, shrink=b, draws=d, **kw)
            key = tuple(cols)
            if key not in memo:
                memo[key] = float(case.score(*case.predict(cols)))
            row[name] = memo[key]
            row["k_" + name] = len(cols)
        rows.append(row)
        if len(rows) % 75 == 0:
            print(len(rows), flush=True)
    pd.DataFrame(rows).sort_values("i").to_csv(
        "results/minpi-study/final-pilot-1215/width.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
