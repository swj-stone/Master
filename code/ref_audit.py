"""Seal the new evidence only after matching independent comparisons."""

import argparse
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from ref_summary import ROOT, METHODS, analyze

BASE = ROOT.parents[1]
LOCK = ROOT / "evidence.json"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def data(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip")


def check():
    notes = json.loads((ROOT / "study/audit.json").read_bytes())
    assert notes["panels"] == 6140 and notes["maximum_error"] <= 1e-12
    assert notes["lock"] == digest(ROOT / "study/lock.json")
    assert notes["scores"] == digest(ROOT / "study/scores.csv")
    assert notes["script"] == digest(BASE / "code/ref_study.py")
    inputs = json.loads((ROOT / "study/lock.json").read_bytes())
    assert inputs["plan"] == digest(ROOT / "PLAN.md")
    for n, v in inputs["files"].items():
        assert v == digest(BASE / f"code/{n}.py")
    rows = data("study/scores")
    means, contrasts, tasks = analyze(rows)
    for name, expected in [
        ("means", means),
        ("contrasts", contrasts),
        ("tasks", tasks),
    ]:
        pd.testing.assert_frame_equal(
            expected, data("comparison/" + name), check_exact=True
        )
    # Read tallies from the sealed choices, counting same decisions separately from cost ties.
    changed = []
    for r in inputs["records"]:
        picks = r["choices"]
        assert set(picks) == set(METHODS)
        assert all(
            choices and set(choices) <= set(range(8)) for choices in picks.values()
        )
        assert all(set(picks[m]) <= set(picks["initial"]) for m in ["h_tie", "g_tie"])
        changed.append(int(set(picks["g_all"]) != set(picks["h_all"])))
    np.testing.assert_array_equal(np.repeat(changed, 4), rows.changed)
    base = contrasts.query(
        "target=='G' and left=='g_all' and right in ['center','g_mean']"
    )
    other = data("controls/summary")
    other = other[other.study != "original"].copy()
    other["study"] = other.study.replace({"ten": "original", "four": "extra"})
    other["right"] = other.comparator.replace({"mean": "g_mean"})
    merged = base.merge(
        other, on=["study", "split", "rho", "metric", "right"], validate="one_to_one"
    )
    assert len(merged) == 64
    for k in ["delta", "low", "high", "wins", "ties", "losses"]:
        np.testing.assert_allclose(
            merged[k + "_x"], merged[k + "_y"], atol=1e-12, rtol=0
        )
    for row in contrasts.query(
        "study=='sweep' and target=='H' and left=='h_all' and right=='g_all'"
    ).itertuples():
        x = rows[
            (rows.rho == row.rho) & (rows.metric == row.metric) & (rows.target == "H")
        ]
        ci = ttest_rel(x.h_all, x.g_all).confidence_interval()
        np.testing.assert_allclose(ci, [row.low, row.high], atol=1e-12, rtol=0)
    print(
        "Cost summaries, choices, 64 shared contrasts and 24 paired intervals verified."
    )


def inventory():
    files = [
        f
        for f in ROOT.rglob("*")
        if f.is_file() and f.name != "README.md" and f != LOCK
    ]
    files += [
        BASE / "code" / ("ref_" + name + ".py")
        for name in ["risk", "study", "match", "controls", "summary", "audit"]
    ]
    files += [
        ROOT.parent / name / "evidence.json"
        for name in ["dispatch", "review", "nomination"]
    ]
    return {f.relative_to(BASE).as_posix(): digest(f) for f in sorted(files)}


def verify():
    current = inventory()
    old = json.loads(LOCK.read_bytes())
    if current != old:
        raise ValueError(
            [k for k in current.keys() | old.keys() if current.get(k) != old.get(k)]
        )
    print("Verified", len(old), "artifacts.", digest(LOCK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
    if flags.freeze:
        with LOCK.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(inventory(), out, indent=2)
            out.write("\n")
    verify()
