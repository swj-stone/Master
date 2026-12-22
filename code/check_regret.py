"""Verify the two-score decision bound on all locked pair tables."""

import csv
import json
from statistics import fmean

from run_index import DATASETS, EPS, N, OUT
from fronts import hv


def check(p, o):
    assert len(p["pairs"]) == 28
    features = p["features"]
    a, c = {}, {}
    realized = {}
    for r in p["pairs"]:
        i, h, d = r["i"], r["h"], r["pair"]
        x, y = features[i], features[h]
        a[d] = max(x["order0"], y["order0"])
        c[d] = (
            x["order0"]
            + y["order0"]
            + min(x["order1"] - x["order0"], y["order1"] - y["order0"])
        )
        assert abs(a[d] - r["lower"]) <= EPS and abs(c[d] - r["bound"]) <= EPS
        realized[d] = r["joint"]
    selected = p["selected"]["bound"]
    gap = min(c.values()) - min(a.values())
    excess = fmean(realized[d] for d in selected) - min(realized.values())
    assert -EPS <= excess <= gap + 2 * EPS
    # Directly evaluate the retrospective test envelope on all allowed pairs.
    t = {int(m): min(1, max(0, u)) for m, u in o["test"].items()}
    delta = max(abs(min(1, max(0, p["scores"][str(m)])) - u) for m, u in t.items())
    best = {d: hv({m: u for m, u in t.items() if not m & d}, N) for d in a}
    regret = max(best.values()) - min(best[d] for d in selected)
    upper = gap + 2 * ((N - 1) / N + 0.1) * delta
    assert 0 <= regret <= upper + 2 * EPS
    return dict(
        dataset=p["dataset"],
        fold=p["fold"],
        min_upper=min(c.values()),
        min_lower=min(a.values()),
        gap=gap,
        discovery_excess=excess,
        max_score_shift=delta,
        test_envelope_regret_worst_tie=regret,
        limit=upper,
    )


def main():
    rows = []
    for name in DATASETS:
        for f in range(5):
            root = OUT / name / str(f)
            rows.append(
                check(
                    json.loads((root / "plan.json").read_bytes()),
                    json.loads((root / "outcomes.json").read_bytes()),
                )
            )
    with (OUT / "regret.csv").open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("Gaps at numerical zero", sum(r["gap"] <= EPS for r in rows))
    for metric in (
        "gap",
        "discovery_excess",
        "test_envelope_regret_worst_tie",
        "limit",
    ):
        print(metric, fmean(r[metric] for r in rows))


if __name__ == "__main__":
    main()
