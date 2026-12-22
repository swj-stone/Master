"""Replay Segment weights, endpoint risks and external ties on 450 games.

Run python code/segment_diagnostics.py [--show-ties]. No model fits or writes.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, median

from segment import EPS, _knots, solve_segment

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "regret"
PAIRS = [d for d in range(256) if d.bit_count() == 2]
MODELS = {
    d: sorted((s for s in range(256) if not d & s), key=int.bit_count) for d in PAIRS
}


def read(path):
    return json.loads(path.read_bytes())


def clip(scores):
    return [max(0.0, min(1.0, v)) for v in scores]


def evaluate(scores):
    """Maximize over survivors at each budget, retaining a deterministic witness."""
    fronts, values = {}, {}
    for d, models in MODELS.items():
        # Models are sorted by size and then mask. The first tied maximum wins.
        winners = tuple(
            max((s for s in models if s.bit_count() <= j), key=scores.__getitem__)
            for j in range(7)
        )
        fronts[d] = winners
        # Budget six also covers the strips at seven and eight.
        values[d] = sum(scores[s] for s in winners[:6]) / 8 + 0.35 * scores[winners[6]]
    peak = max(values.values())
    return {d: peak - v for d, v in values.items()}, fronts


def replay(path, external, show_ties):
    val = read(path)
    name, f = val["dataset"], val["fold"]
    real = path.parent.name == "real"
    plan = read(ROOT / "segment_plans" / path.name)
    x, y = clip(val["first"]), clip(val["second"])
    result = solve_segment(x, y)
    sizes = []
    pooled = {0.0, 1.0}
    for d, models in MODELS.items():
        knots = _knots([(x[s], y[s], s.bit_count()) for s in models], 6)
        assert len(knots) == plan["segment"]["knots"][str(d)]
        sizes.append(2 + len(knots))
        pooled.update(knots)
    a, b = evaluate(x)[0], evaluate(y)[0]
    endpoints = {d: max(a[d], b[d]) for d in PAIRS}
    cutoff = min(endpoints.values()) + EPS
    ends = [d for d in PAIRS if endpoints[d] <= cutoff]
    segment = result["selected"]
    assert ends == sorted(plan["chosen"]["two_views"])
    assert segment == sorted(plan["chosen"]["segment"])
    interior = sum(result["risks"][d] > endpoints[d] + EPS for d in PAIRS)
    inferior = fmean(result["risks"][d] for d in ends) > result["value"] + EPS
    if real:
        table = read(ROOT.parent / "index" / name / str(f) / "outcomes.json")["test"]
        truth = [table[str(m)] for m in range(256)]
    else:
        truth = read(ROOT / "simulation" / path.name)["population"]
    regret, fronts = evaluate(clip(truth))
    left, right = (fmean(regret[d] for d in actions) for actions in (segment, ends))
    assert abs(left - external[name, f, "segment"]) <= EPS
    assert abs(right - external[name, f, "two_views"]) <= EPS
    tie = abs(left - right) <= EPS
    extra = tie and ends != segment
    # Check every selected deletion, so averaging cannot hide different masks.
    same_front = len({fronts[d] for d in segment + ends}) == 1
    if extra and show_ties:
        print(
            f"{path.stem}  Segment {segment}, Endpoints {ends}, regret {left:.9g}, same masks {same_front}"
        )
    return dict(
        sizes=sizes,
        q=len(pooled),
        interior=interior,
        changed=ends != segment,
        inferior=inferior,
        tie=tie,
        extra=extra,
        shared=extra and same_front,
        zero=extra and max(left, right) <= EPS,
        singles=extra and len(segment) == len(ends) == 1,
        win=left < right - EPS,
        loss=left > right + EPS,
    )


def summary(name, rows):
    def spread(values):
        return f"{median(values):g} [{min(values)},{max(values)}]"

    def total(key):
        return sum(r[key] for r in rows)

    sizes = [k for r in rows for k in r["sizes"]]
    print(
        f"{name} ({len(rows)} games)  |K_B| {spread(sizes)}, |Q| {spread([r['q'] for r in rows])}, "
        f"weights {sum(sizes)} -> {total('q')} pooled"
    )
    print(
        f"  Interior raises risk for {total('interior')}/{len(sizes)} deletions "
        f"in {sum(r['interior'] > 0 for r in rows)} games. "
        f"Different choices {total('changed')}, higher segment risk for Endpoints {total('inferior')}."
    )
    print(
        f"  External W/T/L {total('win')}/{total('tie')}/{total('loss')}. "
        f"Ties with different sets {total('extra')} "
        f"(same masks {total('shared')}, zero regret {total('zero')}, both singleton {total('singles')})."
    )


def diabetes_example(external):
    """Reproduce the comparison at budget four in the fourth Diabetes rotation."""
    name = "diabetes-3.json"
    panel = read(ROOT / "real" / name)
    choices = read(ROOT / "segment_plans" / name)["chosen"]
    table = read(ROOT.parent / "index/diabetes/3/outcomes.json")["test"]
    test = clip(table[str(i)] for i in range(256))
    a, b = clip(panel["first"]), clip(panel["second"])
    mid = [(x + y) / 2 for x, y in zip(a, b)]
    frozen = evaluate(mid)[1]
    risks, fronts = evaluate(test)
    (seg,), (ban,) = choices["segment"], choices["banzhaf"]
    assert frozen[seg] == frozen[ban]
    bp = 1 << panel["labels"].index("bp")
    assert seg & bp and not ban & bp
    assert fronts[ban][4] & bp and fronts[ban][4] not in frozen[ban]
    gaps = [
        external["diabetes", f, "segment"] - external["diabetes", f, "banzhaf"]
        for f in range(5)
    ]
    assert abs(gaps[3] - risks[seg] + risks[ban]) <= EPS
    print(
        f"Diabetes rotation 4, identical midpoint masks {frozen[seg]}, "
        f"budget 4 test R2 {test[fronts[seg][4]]:.6f} vs {test[fronts[ban][4]]:.6f}, "
        f"share of net regret gap {gaps[3] / sum(gaps):.2%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-ties",
        action="store_true",
        help="list ties with different minimizing sets",
    )
    args = parser.parse_args()
    with (ROOT / "segment_folds.csv").open(encoding="utf-8-sig", newline="") as stream:
        external = {
            (r["dataset"], int(r["fold"]), r["method"]): float(r["regret"])
            for r in csv.DictReader(stream)
            if r["method"] in ("segment", "two_views", "banzhaf")
        }
    groups = {}
    for name, folder, pattern, n in (
        ("real", "real", "*.json", 50),
        ("independent", "fresh", "independent-*.json", 200),
        ("substitutes", "fresh", "substitutes-*.json", 200),
    ):
        paths = sorted((ROOT / folder).glob(pattern))
        assert len(paths) == n
        groups[name] = [replay(p, external, args.show_ties) for p in paths]
        summary(name, groups[name])
    summary("fresh", groups["independent"] + groups["substitutes"])
    diabetes_example(external)


if __name__ == "__main__":
    main()
