"""Check paired seed inference, task aggregation, the curve and immutable inputs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "analysis" / "nomination"
LOCK = ROOT / "evidence.json"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip")


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=False)


def sweep():
    audit = json.loads((ROOT / "sweep/audit.json").read_bytes())
    assert digest(ROOT / "sweep/lock.json") == audit["lock"]
    assert digest(ROOT / "PLAN.md") == audit["plan"]
    for f, h in audit["outputs"].items():
        assert digest(ROOT / "sweep" / f) == h
    raw = read("sweep/costs")
    assert raw.shape[0] == 12000 and not raw.duplicated(["rho", "metric", "seed"]).any()
    costs = raw[raw.metric == "L"].pivot(
        index="seed", columns="rho", values=["p1", "p0"]
    )
    d = costs["p1"] - costs["p0"]
    assert d.shape == (500, 12) and list(d.index) == list(range(894000, 894500))
    diff = d[0.95] - d[0.0]
    main = read("sweep/primary").iloc[0]
    interval = stats.ttest_rel(d[0.95], d[0.0]).confidence_interval()
    equal(
        [main.delta, main.se, main.low, main.high], [diff.mean(), diff.sem(), *interval]
    )
    h = read("sweep/contrasts")
    for r in h.itertuples():
        block = raw[(raw.rho == r.rho) & (raw.metric == r.metric)]
        x, y = block[r.left], block[r.right]
        assert len(x) == 500
        equal(
            [r.delta, r.low, r.high],
            [(x - y).mean(), *stats.ttest_rel(x, y).confidence_interval()],
        )
    print(
        f"Change in mean difference {diff.mean():.8f}, 95% interval {tuple(map(float, interval))}"
    )


def benchmarks():
    rows = read("tasks/folds")
    assert len(rows) == 80 and rows.task.nunique() == 4
    for lev in ["task", "summary"]:
        keys = ["regime", "metric"] + (["task"] if lev == "task" else [])
        values = rows.groupby(keys).mean(numeric_only=True).drop(columns="fold")
        out = (
            read("tasks/tasks" if lev == "task" else "tasks/summary")
            .set_index(keys)
            .sort_index()
        )
        equal(values[out.columns].values, out.values)
    focus = rows.query("metric=='L' and regime=='pc'")
    assert len(focus) == 20 and (focus.outside > 0).sum() == 3
    assert (abs(focus.unrestricted_minus_restricted) > 1e-12).sum() == 2
    print(
        "Four tasks, 20 rotations, 40 panels. Outside in 3 PC rotations, locked cost changed in 2."
    )
    q = read("archive/quotas").set_index("alpha")
    assert q.loc[0.95, "all_28"] == 39 and len(q) == 6
    ab = read("archive/ablation")
    assert len(ab) == 4
    points = read("shares").set_index("share")
    equal(points.index, np.linspace(0.0, 1.0, 201))
    # Compare five marker locations with the archived independent calculation.
    from dispatch_figures import workload

    p = pd.read_csv(ROOT.parent / "dispatch/panel_summary.csv").set_index(
        ["regime", "metric", "method"]
    )
    ref = workload(p)
    equal(points.iloc[::50][ref.index].values, ref.T.values / 1000)
    print("Grid markers reproduced from the archived decisions and menus.")


def inventory():
    files = [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and p != LOCK and p.name != "README.md"
    ]
    files += [
        BASE / "code" / ("nom_" + stem + ".py")
        for stem in ["archive", "identify", "shares", "sweep", "tasks", "audit"]
    ]
    files += [ROOT.parent / study / "evidence.json" for study in ["dispatch", "review"]]
    return {p.relative_to(BASE).as_posix(): digest(p) for p in sorted(files)}


def verify():
    saved = json.loads(LOCK.read_bytes())
    current = inventory()
    if current != saved:
        raise ValueError(
            [p for p in current.keys() | saved.keys() if current.get(p) != saved.get(p)]
        )
    print(f"Verified {len(saved)} artifacts.", digest(LOCK))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    create = cli.parse_args().freeze
    sweep()
    benchmarks()
    if create:
        with LOCK.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(inventory(), out, indent=2)
            out.write("\n")
    verify()
