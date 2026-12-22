"""Exact four-group nonidentification examples for advance nomination."""

import json
from fractions import Fraction as F
from itertools import combinations, pairwise
from pathlib import Path


GROUPS = (1, 2, 3, 4)
N = frozenset(GROUPS)
SETS = [frozenset(s) for j in range(5) for s in combinations(GROUPS, j)]
PAIRS = [s for s in SETS if len(s) == 2]
WEIGHTS = [F(1, 4)] * 4 + [F(1, 10)]
OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "analysis/nomination/identification/certificate.json"
)


def label(pair):
    return "".join(map(str, sorted(pair)))


def table(family, b):
    """Build scores for retained sets, indexing size-two scores by deletion."""
    scores = {s: F(len(s) >= 3) for s in SETS}
    for pair in PAIRS:
        if family == "binary":
            value = F(b in pair)
        elif family == "matching":
            value = F(1) if label(pair) in {"12", "34"} else F(3, 4) * (b in pair)
        else:
            raise ValueError(family)
        scores[N - pair] = value
    return scores


def characterize(scores):
    """Enumerate every subset and every nonempty interval of constant games."""
    edges = {
        i: [(scores[s], scores[s | {i}]) for s in SETS if i not in s] for i in GROUPS
    }
    assert all(x <= y for row in edges.values() for x, y in row)
    # With score >= q, values throughout (lo, hi] equal those at hi.
    levels = sorted({F(0), F(1), *scores.values()})
    profiles = {
        f"({lo},{hi}]": [
            min((y >= hi) - (x >= hi) for x, y in row) for row in edges.values()
        ]
        for lo, hi in pairwise(levels)
    }

    def curve(deleted):
        return [
            max(scores[s] for s in SETS if s.isdisjoint(deleted) and len(s) <= j)
            for j in range(5)
        ]

    hv = {p: sum(w * x for w, x in zip(WEIGHTS, curve(p), strict=True)) for p in PAIRS}
    risk = {p: max(hv.values()) - hv[p] for p in PAIRS}
    m = {i: min(risk[p] for p in PAIRS if i in p) for i in GROUPS}
    costs = [
        max(risk[frozenset((i, h))] - m[h] for h in GROUPS if h != i) for i in GROUPS
    ]
    return dict(
        minpi=profiles,
        unrestricted=curve(set()),
        initial=[m[i] - min(risk.values()) for i in GROUPS],
        optimal_pairs=[label(p) for p in PAIRS if risk[p] == min(risk.values())],
        complement_scores=[scores[N - p] for p in PAIRS],
        risk=list(risk.values()),
        conditional=costs,
    )


def certificate(family):
    rows = [characterize(table(family, b)) for b in GROUPS]
    common = ("minpi", "unrestricted", "initial")
    if family == "matching":
        common += ("optimal_pairs",)
    assert all(row[k] == rows[0][k] for row in rows for k in common)
    assert all(x == [0] * 4 for x in rows[0]["minpi"].values())
    assert rows[0]["unrestricted"] == [0, 0, 1, 1, 1]
    assert rows[0]["initial"] == [0] * 4
    losses = []
    for b, row in zip(GROUPS, rows, strict=True):
        costs = row["conditional"]
        assert [i for i, c in enumerate(costs, 1) if c == min(costs)] == [b]
        losses.append([c - min(costs) for c in costs])
    # Any fixed lottery on nominees costs at least the smallest column mean
    # against uniform tables. Uniform nomination costs at most the largest
    # row mean against any table. Equality certifies the minimax value.
    lower = min(sum(col) / 4 for col in zip(*losses, strict=True))
    upper = max(sum(row) / 4 for row in losses)
    assert lower == upper
    return dict(
        summaries={k: rows[0][k] for k in common},
        by_unique_nominee={
            b: {k: v for k, v in row.items() if k not in common}
            for b, row in zip(GROUPS, rows, strict=True)
        },
        excess_by_table_and_nominee=losses,
        uniform_table_lower=lower,
        uniform_nominee_upper=upper,
    )


def main():
    result = dict(
        groups=GROUPS,
        deletion_order=[label(p) for p in PAIRS],
        weights=WEIGHTS,
        binary=certificate("binary"),
        matching=certificate("matching"),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    for family in ("binary", "matching"):
        print(family, "minimax expected excess", result[family]["uniform_table_lower"])


if __name__ == "__main__":
    main()
