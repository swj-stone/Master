"""Exact identification and reference checks. Group labels are one-based."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, pairwise, permutations
import json
from math import comb
from pathlib import Path

from nom_identify import table as four_table

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "reference"
PLAN = "a846441f87f999a7aa25554944d35f2d92e4845be1b3e2beda308edb098d2792"
OUTPUT = ROOT / "matching" / "certificate.json"
ZERO, ONE = F(0), F(1)


def matching(n):
    return {frozenset([i, i + 1]) for i in range(1, n, 2)}


def six_table(eta=F(1, 4)):
    """Scores of four-element subsets are indexed by the deleted pair."""
    if not ZERO < eta < F(1, 2):
        raise ValueError("Need 0 < eta < 1/2 to preserve the exact matching.")
    groups = frozenset(range(1, 7))
    u = {frozenset(s): F(k > 4) for k in range(7) for s in combinations(groups, k)}
    for i, j in combinations(sorted(groups), 2):
        edge = frozenset([i, j])
        d = F(1, 2)
        if edge in matching(6):
            d = ZERO
        elif (i, j) in {(2, 3), (2, 5), (4, 6)}:
            d += eta
        elif (i, j) in {(2, 4), (2, 6), (3, 5)}:
            d -= eta
        u[groups - edge] = ONE - d
    return u


def minimizing(values):
    return [i for i, value in enumerate(values, 1) if value == min(values)]


def risk_rows(payoffs, n, restricted):
    """Rows are first withdrawals h. Maximize over scenarios before centering."""
    groups = range(1, n + 1)
    rows = []
    for h in groups:
        best = [
            max(v for pair, v in phi.items() if not restricted or h in pair)
            for phi in payoffs
        ]
        rows.append(
            [
                None
                if i == h
                else max(
                    b - phi[frozenset([i, h])]
                    for b, phi in zip(best, payoffs, strict=True)
                )
                for i in groups
            ]
        )
    minima = [min(x for x in row if x is not None) for row in rows]
    columns = [
        [row[j] - m for row, m in zip(rows, minima, strict=True) if row[j] is not None]
        for j in range(n)
    ]
    return rows, minima, list(map(max, columns)), [sum(c) / (n - 1) for c in columns]


def summarize(u, n):
    """Enumerate all budgets, raw insertion layers and complete threshold cells."""
    groups = range(1, n + 1)
    pairs = [frozenset(p) for p in combinations(groups, 2)]
    assert len(u) == 2**n
    edges = [
        [(len(s), x, u[s | {i}]) for s, x in u.items() if i not in s] for i in groups
    ]
    assert all(0 <= x <= y <= 1 for row in edges for _, x, y in row)
    # Scores at the right endpoint represent the binary games throughout (lo, hi].
    levels = sorted(set(u.values()) | {ZERO, ONE})
    profiles = {
        f"({lo},{hi}]": [min((y >= hi) - (x >= hi) for _, x, y in row) for row in edges]
        for lo, hi in pairwise(levels)
    }
    layers = [
        [sum(y - x for k, x, y in row if k == j) for j in range(n)] for row in edges
    ]

    def curve(deleted):
        return [
            max(v for s, v in u.items() if s.isdisjoint(deleted) and len(s) <= j)
            for j in range(n + 1)
        ]

    weights = [F(1, n)] * n + [F(1, 10)]
    phi = {p: sum(x * w for x, w in zip(curve(p), weights, strict=True)) for p in pairs}
    rows, low, worst, mean = risk_rows([phi], n, False)
    assert risk_rows([phi], n, True)[2:] == (worst, mean)
    return dict(
        threshold_minpi=profiles,
        budget=curve(set()),
        after_single=[curve({i}) for i in groups],
        optimal=[pair for pair in pairs if phi[pair] == max(phi.values())],
        initial=[x - min(low) for x in low],
        raw_layer_sums=layers,
        banzhaf=[sum(layer) / 2 ** (n - 1) for layer in layers],
        shapley=[
            sum(x / (n * comb(n - 1, j)) for j, x in enumerate(layer))
            for layer in layers
        ],
        mean=mean,
        conditional=worst,
        risks=rows,
    )


def family(n, eta=F(1, 4)):
    """Check every matching-preserving relabeling. Retain one witness per nominee."""
    u = four_table("matching", 1) if n == 4 else six_table(eta)
    assert n in (4, 6)
    pairs = matching(n)
    common = None
    witnesses = {}
    count = 0
    for order in permutations(range(1, n + 1)):

        def rename(s):
            return frozenset(order[i - 1] for i in s)

        if {rename(p) for p in pairs} != pairs:
            continue
        count += 1
        data = summarize({rename(s): v for s, v in u.items()}, n)
        assert set(data["optimal"]) == pairs
        data["optimal"] = [sorted(p) for p in data["optimal"]]
        nominee = order[0]
        assert minimizing(data["conditional"]) == [nominee]
        assert data["initial"] == [0] * n
        assert all(row == [0] * n for row in data["threshold_minpi"].values())
        assert data["budget"] == [0] * (n - 2) + [1] * 3
        assert data["after_single"] == [data["budget"]] * n
        varying = {"risks", "conditional"}
        if n == 4:
            for key in ("mean", "shapley", "banzhaf"):
                assert minimizing(data[key]) == [nominee]
            varying.update(("mean", "shapley", "banzhaf", "raw_layer_sums"))
        else:
            h = F(13, 30)
            assert data["raw_layer_sums"] == [[0, 0, 0, 6, 2, 0]] * n
            assert data["shapley"] == [F(1, 6)] * n
            assert data["banzhaf"] == [F(1, 4)] * n
            assert data["mean"] == [2 * h / 5] * n
            assert data["conditional"] == [
                h / 2 if i == nominee else h * (F(1, 2) + eta) for i in range(1, n + 1)
            ]
        fixed = {k: v for k, v in data.items() if k not in varying}
        common = common or fixed
        assert fixed == common
        witnesses.setdefault(
            nominee,
            dict(order=order, **{k: v for k, v in data.items() if k in varying}),
        )

    assert len(witnesses) == n
    # Uniform tables bound any lottery from below. Uniform nomination attains the bound.
    loss = []
    for i in range(1, n + 1):
        c = witnesses[i]["conditional"]
        loss.append([v - min(c) for v in c])
    lower = min(sum(column) / n for column in zip(*loss, strict=True))
    upper = max(sum(row) / n for row in loss)
    assert lower == upper == (F(27, 80) if n == 4 else F(13, 36) * eta)
    return dict(
        relabelings=count,
        common=common,
        witnesses=witnesses,
        minimax_expected_excess=lower,
    )


def reversal():
    """Risk/W for three groups. Every surviving singleton is affine and nonnegative."""
    singles = [(ONE, ZERO), (ZERO, F(9, 10)), (F(2, 5), F(2, 5))]
    # With one survivor, regret is a maximum of affine differences on [0,1].
    payoffs = [
        {frozenset({1, 2, 3} - {i}): v for i, v in enumerate(endpoints, 1)}
        for endpoints in zip(*singles, strict=True)
    ]
    out = {}
    for target in ("G", "H"):
        rows, low, costs, _ = risk_rows(payoffs, 3, target == "H")
        out[target] = dict(
            rows=rows, minima=low, conditional=costs, optimal=minimizing(costs)
        )
    g, h = out["G"], out["H"]
    assert g["conditional"] == [F(1, 10), 0, F(2, 5)]
    assert h["conditional"] == [F(1, 5), F(1, 10), 0]
    spans = []
    for a, b in zip(g["rows"], h["rows"], strict=True):
        d = [x - y for x, y in zip(a, b, strict=True) if x is not None]
        spans.append(max(d) - min(d))
    out["row_spans"] = spans
    assert max(
        abs(x - y) for x, y in zip(g["conditional"], h["conditional"], strict=True)
    ) <= max(spans)
    return out


def main():
    if not __debug__ or sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise RuntimeError("Use the frozen design and enable assertions.")
    result = dict(
        plan=PLAN,
        convention="Rows h, columns i, one-based. Three-group risks divided by W.",
        four=family(4),
        six=family(6),
        six_eta={
            str(eta): family(6, eta)["minimax_expected_excess"]
            for eta in [F(1, 16), F(1, 8), F(1, 3), F(49, 100)]
        },
        switch=reversal(),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(result, indent=2, sort_keys=True, default=str) + "\n").encode()
    if not OUTPUT.exists():
        with OUTPUT.open("xb") as stream:
            stream.write(raw)
    if OUTPUT.read_bytes() != raw:
        raise ValueError("Existing certificate differs")
    print(
        "Exact four/six minimax excess:",
        result["four"]["minimax_expected_excess"],
        result["six"]["minimax_expected_excess"],
    )
    print(
        "G/H unique nominees:",
        result["switch"]["G"]["optimal"],
        result["switch"]["H"]["optimal"],
    )


if __name__ == "__main__":
    main()
