"""Typeset comparisons from the checked score-level follow-up."""

import pandas as pd

from cohort_figures import table
from review_audit import read, ROOT, LOCK, BASE, digest
import json


def fmt(x):
    return f"{1000 * x:.3f}"


def check_lock():
    for name, h in json.loads(LOCK.read_bytes()).items():
        if digest(BASE / name) != h:
            raise ValueError(name)


def component_rows():
    check_lock()
    result = read("decomposition/summary").query("regime=='pc'").set_index("method")
    assert (result.policy - result.attainable - result.choice).abs().max() < 1e-12
    return result


def figure_labels():
    data = read("mechanism/example")
    matrix = read("mechanism/matrix").set_index("nominee")
    assert list(data.group) == list(range(1, 9))
    ans = []
    for r in data.itertuples():
        row = matrix.loc[r.group]
        assert abs(row.max() - r.conditional) < 1e-12
        h = [str(j) for j in json.loads(r.worst_predecessors)]
        assert h == [c[1:] for c in row.index if abs(row[c] - row.max()) <= 1e-12]
        ans.append(",".join(h))
    return ans


def write_review():
    check_lock()
    t = read("ties/means").set_index(["design", "metric"])
    names = {
        "p0": "Initial, uniform",
        "p0_banzhaf": "Initial, Banzhaf",
        "p0_p1": "Initial, worst",
        "p0_mean": "Initial, mean",
        "p1": "All, worst",
        "mean": "All, mean",
        "center": "Center conditional",
    }
    table(
        "review-nominees",
        [
            [label]
            + [
                fmt(t.loc[(d, m), x])
                for d in ["independent", "correlated", "pc", "random"]
                for m in ["opportunity", "policy"]
            ]
            for x, label in names.items()
        ],
    )
    c = read("ties/contrasts").set_index(["design", "metric", "left", "right"])
    pairs = [
        ("p0_banzhaf", "p0"),
        ("p0_p1", "p0"),
        ("p0_p1", "p0_banzhaf"),
        ("p1", "p0_p1"),
        ("p1", "mean"),
    ]
    comparisons = []
    for i, j in pairs:
        row = [names[i] + " $-$ " + names[j]]
        for d, m in [("correlated", "opportunity"), ("pc", "policy")]:
            obs = c.loc[(d, m, i, j)]
            row += [f"${fmt(obs.delta)}$", f"$[{fmt(obs.low)},{fmt(obs.high)}]$"]
        comparisons.append(row)
    table("review-effects", comparisons)
    q = read("quota/summary").set_index(["regime", "alpha"])
    records = []
    for a in sorted(q.index.get_level_values("alpha").unique()):
        row = [f"{100 * a:g}"]
        for g in ("pc", "random"):
            obs = q.loc[(g, a)]
            row.extend(
                [
                    int(obs.tied),
                    f"{obs.mean_pairs:.2f}",
                    int(obs.all_28),
                    fmt(obs.policy),
                ]
            )
        records.append(row)
    table("review-quotas", records)

    ep = read("endpoints/summary").set_index("regime")
    times = read("endpoints/timing_summary").set_index(["regime", "method"])
    timing = []
    for g, label in [("pc", "Covariate"), ("random", "Random")]:
        r = ep.loc[g]
        timing.append(
            [
                label,
                int(r.interior),
                int(r.any_interior),
                int(r.changed),
                int(r.certified),
                fmt(r.mean_bound),
                fmt(r.mean_excess),
                fmt(r.max_excess),
            ]
        )
    table("review-ep", timing)
    table(
        "review-time",
        [
            [label]
            + [
                f"{times.loc[(g, m), 'median_ms']:.3f}"
                for m in ["endpoints", "bound", "segment", "fallback", "profile"]
            ]
            for g, label in [("pc", "Covariate"), ("random", "Random")]
        ],
    )
    matrix = read("mechanism/matrix").set_index("nominee")
    table(
        "review-matrix",
        [
            [i] + ["---" if pd.isna(x) else fmt(x) for x in row]
            for i, row in matrix.iterrows()
        ],
    )
    assert (ROOT / "transfer/means.json").is_file()


if __name__ == "__main__":
    write_review()
