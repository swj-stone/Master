"""Compare the original G-All decisions with G-Mean and midpoint nominations.

Use the exact archived sets, including all ties. Averaging conditional costs
over a nominated set precedes comparing the rules. No new decisions are fitted.
"""

import json
from statistics import fmean

import nom_tasks
import numpy as np
import pandas as pd

from nom_archive import close, paired
from nom_audit import ROOT, digest, read, verify
import review_ties as old

OUT = ROOT.parent / "reference" / "controls"
EPS = old.EPS
METHODS = ("p1", "mean", "center")


def archive():
    """Re-score original seeds and ten tasks on the old external pair tables."""
    lock = old.nominations()
    assert lock == (old.DEST / "lock.json").read_bytes()
    decisions = json.loads(lock)["nominations"]
    rows, _, _ = old.evaluate(decisions, old.verify_plan())
    lookup = {(r["design"], r["task"], r["fold"]): r["choices"] for r in decisions}
    for row in rows:
        if row["metric"] == "fixed":
            continue
        g, task, fold = row["design"], row["task"], row["fold"]
        metric = "L" if row["metric"] == "policy" else "Rv"
        choices = lookup[g, task, fold]
        if g in old.SIM:
            rho = 0.95 if g == "correlated" else 0.0
            yield "original", "gaussian", rho, metric, task, fold, choices, row
        else:
            yield "ten", g, "", metric, task, fold, choices, row


def sweep():
    """Recompute rule costs using all eight per-nominee costs for each draw."""
    data = json.loads((ROOT / "sweep/lock.json").read_bytes())["records"]
    lookup = {(r["rho"], r["seed"]): r["choices"] for r in data}
    assert len(lookup) == len(data) == 6000
    for row in read("sweep/costs").to_dict("records"):
        rho, seed = row["rho"], row["seed"]
        choices = lookup[rho, seed]
        scores = {k: fmean(row[f"g{i}"] for i in choices[k]) for k in METHODS}
        assert all(abs(scores[k] - row[k]) <= EPS for k in METHODS)
        yield "sweep", "gaussian", rho, row["metric"], seed, 0, choices, scores


def additional():
    """Replay the four additional tasks from score tables without raw rows."""
    directory = ROOT / "tasks"
    val, lock, test = [
        json.loads((directory / f"{k}.json").read_bytes())
        for k in ("validation", "lock", "external")
    ]
    assert nom_tasks.lock(directory, val, False) == test["lock"]
    for v, plan, ext in zip(val, lock["choices"], test["tests"], strict=True):
        for row in nom_tasks.evaluate(v, plan, ext):
            regime = row["regime"]
            choices = plan[regime]["nominees"]
            yield (
                "four",
                regime,
                "",
                row["metric"],
                row["task"],
                row["fold"],
                dict(choices, p1=choices["unrestricted"]),
                dict(row, p1=row["unrestricted"]),
            )


def comparisons():
    for stream in (archive(), sweep(), additional()):
        for study, split, rho, metric, unit, fold, picks, costs in stream:
            for key in METHODS[1:]:
                left, right = set(picks["p1"]), set(picks[key])
                assert left and right and left | right <= set(range(8))
                delta = costs["p1"] - costs[key]
                same = left == right
                tied = abs(delta) <= EPS
                assert not same or tied
                yield dict(
                    study=study,
                    split=split,
                    rho=rho,
                    metric=metric,
                    unit=unit,
                    fold=fold,
                    comparator=key,
                    all_cost=costs["p1"],
                    other_cost=costs[key],
                    delta=delta,
                    same_set=same,
                    same_singleton=same and len(left) == 1,
                    overlap_only=not same and bool(left & right),
                    cost_tie=tied,
                    tie_only=tied and not same,
                    panel_wins=delta < -EPS,
                    panel_losses=delta > EPS,
                )


def summarize():
    records = pd.DataFrame(comparisons())
    fields = ["study", "split", "rho", "metric", "comparator"]
    assert len(records) == (1100 + 6000 + 40) * 4
    assert not records.duplicated(fields + ["unit", "fold"]).any()
    reference = (
        read("sweep/contrasts")
        .query("left == 'p1'")
        .set_index(["rho", "metric", "right"])
    )
    original = (
        pd.read_csv(old.DEST / "contrasts.csv")
        .query("left == 'p1'")
        .set_index(["design", "metric", "right"])
    )
    counts = [
        "same_set",
        "same_singleton",
        "overlap_only",
        "cost_tie",
        "tie_only",
        "panel_wins",
        "panel_losses",
    ]
    summary, tasks = [], []
    for key, panels in records.groupby(fields, sort=False):
        meta = dict(zip(fields, key, strict=True))
        study, split, rho, metric, other = key
        sim = split == "gaussian"
        by_unit = panels.groupby("unit", sort=True)
        assert by_unit.size().eq(1 if sim else 5).all()
        units = by_unit[["all_cost", "other_cost"]].mean()
        assert len(units) == {"ten": 10, "four": 4}.get(study, 500)
        diff = (units.all_cost - units.other_cost).to_numpy()
        close(diff, by_unit.delta.mean())
        if not sim:
            for (name, row), d in zip(units.iterrows(), diff, strict=True):
                tasks.append(
                    dict(
                        **meta,
                        task=name,
                        **row.to_dict(),
                        delta=d,
                        sign=0 if abs(d) <= EPS else int(np.sign(d)),
                        **by_unit.get_group(name)[counts].sum().to_dict(),
                    )
                )
        if study == "four":
            stats = dict(
                delta=diff.mean(),
                se="",
                low="",
                high="",
                wins=sum(diff < -EPS),
                ties=sum(abs(diff) <= EPS),
                losses=sum(diff > EPS),
            )
        else:
            stats = paired(diff)
            if study == "sweep":
                ref = reference.loc[rho, metric, other]
            else:
                design = ("correlated" if rho else "independent") if sim else split
                ref = original.loc[
                    design, "policy" if metric == "L" else "opportunity", other
                ]
            close(list(stats.values()), ref[list(stats)].to_numpy(dtype=float))
        summary.append(
            dict(
                **meta,
                units=len(units),
                panels=len(panels),
                **units.mean().to_dict(),
                **stats,
                **panels[counts].sum().to_dict(),
            )
        )
    assert len(summary) == 72 and len(tasks) == 112
    return {"summary": summary, "tasks": tasks}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for replay")
    assert (
        digest(ROOT / "evidence.json")
        == "d5f51ff88bd7e29e7afee6bbe586c1e58817160db278bc0a5e0ced5b4f17cdc4"
    )
    verify()
    for key, sha in json.loads(
        (old.DEST.parent / "evidence.json").read_bytes()
    ).items():
        assert digest(ROOT.parents[1] / key) == sha, key
    results = summarize()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    print("Replayed 7,140 panels and checked 64 archived paired contrasts.")
