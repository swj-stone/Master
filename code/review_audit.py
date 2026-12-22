"""Cross-check the review analyses against one another and freeze the results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "analysis" / "review"
SOURCE = ROOT.parent / "dispatch"
KEY = ["regime", "dataset", "fold"]
LOCK = ROOT / "evidence.json"


def read(path):
    return pd.read_csv(ROOT / (path + ".csv"), float_precision="round_trip")


def equal(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    archive = SOURCE / "evidence.json"
    assert (
        digest(archive)
        == "b2b668ad020590091ce8bce9271f94f381dab29e05ec4b79edd281f52eacb427"
    )
    for name, checksum in json.loads(archive.read_bytes()).items():
        assert digest(SOURCE / name) == checksum, name
    witnesses = read("decomposition/witnesses")
    assert len(witnesses) == 2800 and not witnesses.duplicated(KEY + ["mask"]).any()
    assert witnesses.groupby(KEY).size().eq(28).all()
    assert witnesses[["attainable", "choice"]].min().min() >= 0
    equal(witnesses.policy, witnesses.attainable + witnesses.choice)
    assert (witnesses.attainable <= witnesses.oracle + 1e-12).all()
    assert (witnesses.oracle <= witnesses.policy + 1e-12).all()
    assert not (witnesses.attainable_max > witnesses.attainable_min).any()
    assert witnesses.candidates.sum() == 50002
    assert witnesses.query("regime=='pc'").left_only.sum() == 196
    print("Common witnesses checked", len(witnesses))

    panels = read("decomposition/panels").set_index(KEY + ["method"]).sort_index()
    frozen = read("../dispatch/panels").set_index(KEY + ["method"]).sort_index()
    original = frozen.loc[panels.index]
    assert len(original) == 1100 and original.index.is_unique
    equal(panels[["policy", "oracle"]], original[["policy", "oracle"]])
    equal(panels.policy, panels.attainable + panels.choice)
    q = read("quota/panels")
    default = q[q.alpha == 0.95].set_index(KEY).sort_index()
    assert len(q) == 600 and len(default) == 100
    equal(default.policy, panels.xs("minpi", level="method").policy)
    equal(default.uniform_policy, panels.xs("uniform", level="method").policy)
    uniform = q[q.n_pairs == 28]
    equal(uniform.policy, uniform.uniform_policy)
    print("Original losses and quota defaults reproduced")

    ties = read("ties/folds")
    delta = ties.p1 - ties.p0
    equal(delta, (ties.p0_p1 - ties.p0) + (ties.p1 - ties.p0_p1))
    corr = ties.query("design=='correlated' and metric=='opportunity'")
    assert len(corr) == 500 and (corr.p1 < corr.p0 - 1e-12).sum() == 414
    ev = read("ties/events").query("design=='correlated'")
    flag = (corr.p1 - corr.p0_p1).abs() > 1e-12
    assert set(corr.task[flag]) == set(ev.task[ev.only_outside == 1])
    assert flag.sum() == 233
    for (g, metric), group in ties.groupby(["design", "metric"]):
        cols = group.columns[4:]
        row = read("ties/means").query("design==@g and metric==@metric").iloc[0]
        equal(group.groupby("task")[cols].mean().mean(), row[cols].astype(float))
    print("Averaging and backup tie decomposition checked")

    # Compare the endpoint study with the independent dispatch and transfer analyses.
    ep = read("endpoints/panels").set_index(KEY).sort_index()
    excess = (
        original.xs("two_views", level="method").validation
        - original.xs("segment", level="method").validation
    )
    equal(ep.excess, excess)
    assert (ep.bound >= ep.excess - 1e-12).all()
    assert ep.loc[ep.certified == 1].excess.max() <= 1e-12
    raw = read("endpoints/timing_batches")
    assert len(raw) == 2500
    equal(raw.mean_ms, raw.elapsed_ns / 1e6 / raw.reps)
    times = raw.groupby(KEY + ["method"]).mean_ms.median()
    equal(
        times,
        read("endpoints/timing_panels")
        .set_index(KEY + ["method"])
        .sort_index()
        .median_ms,
    )
    equal(
        times.groupby(["regime", "method"]).median(),
        read("endpoints/timing_summary")
        .set_index(["regime", "method"])
        .sort_index()
        .median_ms,
    )
    print("Timing aggregation and endpoint comparison reproduced")

    a = read("decomposition/bounds")
    joined = a.merge(read("transfer/panels"), on=KEY, validate="one_to_one")
    assert len(joined) == 100
    equal(joined.delta_x, joined.delta_y)
    equal(joined.bound, joined.four_W_delta)
    equal(joined.max_fixed_difference, joined.max_abs_error)
    print("Perturbations agree across all 100 panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    check()
    files = [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and p != LOCK and p.name != "README.md"
    ]
    files += [
        p for p in (BASE / "code").glob("*review*.py") if p.name != "review_tables.py"
    ]
    records = {p.relative_to(BASE).as_posix(): digest(p) for p in sorted(files)}
    if args.freeze:
        with LOCK.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(records, out, indent=2)
            out.write("\n")
    saved = json.loads(LOCK.read_bytes())
    if records != saved:
        raise ValueError(
            [k for k in saved.keys() | records.keys() if saved.get(k) != records.get(k)]
        )
    print("Verified", len(records), "review artifacts.", digest(LOCK))


if __name__ == "__main__":
    main()
