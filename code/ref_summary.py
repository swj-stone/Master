"""Paired comparisons, aggregated by task or simulated seed."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "reference"
OUT = ROOT / "comparison"
METHODS = "g_all h_all g_mean h_mean g_tie h_tie initial center".split()
EPS = 1e-12
BOOT = np.random.default_rng(819228).integers(0, 10, (50000, 10))


def estimate(x, kind):
    vals = np.asarray(x, dtype=float)
    n = len(vals)
    if (
        not np.isfinite(vals).all()
        or n != {"original": 10, "extra": 4, "sweep": 500}[kind]
    ):
        raise ValueError((kind, n))
    mean = vals.mean()
    result = dict(
        n=n,
        delta=mean,
        wins=int((vals < -EPS).sum()),
        ties=int((abs(vals) <= EPS).sum()),
        losses=int((vals > EPS).sum()),
    )
    if kind == "original":
        boot = vals[BOOT].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        result.update(low=lo, high=hi, se=boot.std(ddof=1))
    if kind == "sweep":
        se = vals.std(ddof=1) / np.sqrt(n)
        z = t.ppf(0.975, n - 1) * se
        result.update(low=mean - z, high=mean + z, se=se)
    return result


def check(rows):
    counts = rows.groupby(["study", "metric", "target"]).size()
    expected = {
        (s, m, r): n
        for m in ("Rv", "L")
        for r in ("G", "H")
        for s, n in [("original", 100), ("extra", 40), ("sweep", 6000)]
    }
    if counts.to_dict() != expected:
        raise ValueError(counts)
    numeric = rows[METHODS + ["bound", "changed"]]
    if not np.isfinite(numeric).all().all() or numeric.min().min() < -EPS:
        raise ValueError("Invalid costs")
    keys = ["study", "task", "fold", "split", "rho", "seed", "metric"]
    a, b = (rows[rows.target == k].set_index(keys).sort_index() for k in ("G", "H"))
    assert a.index.is_unique and a.index.equals(b.index) and a.changed.equals(b.changed)
    if ((a[METHODS] - b[METHODS]).abs().max(axis=1) > a.bound + EPS).any():
        raise ArithmeticError("Bound on changing reference failed")
    for block in (a, b):
        same = block.loc[block.changed == 0]
        np.testing.assert_allclose(same.g_all, same.h_all, atol=EPS, rtol=0)
    ix = ["rho", "seed", "metric"]
    g = rows.query("target=='G' and study=='sweep'").set_index(ix)
    old = pd.read_csv(ROOT.parent / "nomination/sweep/costs.csv").set_index(ix)
    np.testing.assert_allclose(
        g.sort_index()[["g_all", "g_tie", "initial", "center", "g_mean"]],
        old.sort_index()[["p1", "p0_p1", "p0", "center", "mean"]],
        atol=EPS,
        rtol=0,
    )


def analyze(data):
    check(data)
    parts = []
    comp = []
    individual = []
    for (study, split, rho, metric, target), b in data.groupby(
        ["study", "split", "rho", "metric", "target"], dropna=False
    ):
        meta = dict(study=study, split=split, rho=rho, metric=metric, target=target)
        if study == "sweep":
            if set(b.seed) != set(range(894000, 894500)) or split != "gaussian":
                raise ValueError(meta)
            units = b.set_index("seed").sort_index()
        else:
            if (
                split not in ("pc", "random")
                or not b.groupby("task").fold.nunique().eq(5).all()
            ):
                raise ValueError(meta)
            units = b.groupby("task")[METHODS].mean()
            for task, row in units.iterrows():
                d = b[b.task == task]
                individual.append(
                    dict(
                        **meta,
                        task=task,
                        changed=int(d.changed.sum()),
                        **row.to_dict(),
                        h_minus_g=row.h_all - row.g_all,
                        g_minus_center=row.g_all - row.center,
                        h_minus_center=row.h_all - row.center,
                    )
                )
        if not b.changed.isin([0, 1]).all():
            raise ValueError("changed is a set indicator")
        parts.append(
            dict(
                **meta,
                panels=len(b),
                changed=int(b.changed.sum()),
                bound=b.bound.mean(),
                **units[METHODS].mean().to_dict(),
            )
        )
        for m in ["g", "h"]:
            a = m + "_all"
            for other in [
                "initial",
                "center",
                m + "_mean",
                m + "_tie",
                "h_all" if m == "g" else "g_all",
            ]:
                comp.append(
                    dict(
                        **meta,
                        left=a,
                        right=other,
                        **estimate(units[a] - units[other], study),
                    )
                )
    means = pd.DataFrame(parts)
    contrasts = pd.DataFrame(comp)
    tasks = pd.DataFrame(individual)
    if len(means) != 64 or len(contrasts) != 640 or len(tasks) != 112:
        raise ValueError("Incomplete summary")
    return means, contrasts, tasks


if __name__ == "__main__":
    src = pd.read_csv(ROOT / "study/scores.csv", float_precision="round_trip")
    means, contrasts, tasks = analyze(src)
    OUT.mkdir(exist_ok=True)
    for name, table in (("means", means), ("contrasts", contrasts), ("tasks", tasks)):
        table.to_csv(OUT / (name + ".csv"), index=False, lineterminator="\n")
    print(
        contrasts.query(
            "metric=='L' and target=='H' and left=='h_all' and right=='g_all'"
        ).to_string(index=False)
    )
