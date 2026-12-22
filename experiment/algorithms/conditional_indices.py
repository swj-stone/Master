"""Conditional min-marginals of completing a fixed number of feature deletions."""

import json
from argparse import ArgumentParser
from itertools import combinations
from math import comb, isfinite
from operator import index
from pathlib import Path


def profile(risks, n, r):
    """Recover V, all d_i(T), and the order-by-feature table P from any risk map.

    A key of risks is a bitmask of r deleted groups, numbering features from 0.
    Every r-subset must appear. The value of a partial commitment is minus the
    smallest risk of a completion. Only masks of size at most r are materialized.
    """
    n, r = index(n), index(r)
    if n < 1 or not 1 <= r <= n or len(risks) != comb(n, r):
        raise ValueError("expected one score per r-subset, with 1 <= r <= n")
    if any(
        not 0 <= index(b) < 1 << n or b.bit_count() != r or not isfinite(v)
        for b, v in risks.items()
    ):
        raise ValueError("invalid deletion or non-finite risk")
    value = {b: -v for b, v in risks.items()}
    marginal = {}
    power = [[float("inf")] * n for _ in range(r)]
    for k in reversed(range(r)):
        for members in combinations(range(n), k):
            mask = sum(1 << i for i in members)
            after = {i: value[mask | (1 << i)] for i in range(n) if not mask & (1 << i)}
            value[mask] = max(after.values())
            marginal[mask] = {i: v - value[mask] for i, v in after.items()}
            for i, x in marginal[mask].items():
                power[k][i] = min(power[k][i], x)
    return dict(values=value, marginals=marginal, power=power)


def assess(first, second, r=2, mode="segment"):
    """Two complete validation tables ordered by integer mask, with raw utilities."""
    n = len(first).bit_length() - 1
    if len(first) != len(second) or len(first) != 1 << n or not 1 <= r <= n:
        raise ValueError("supply two complete tables of length 2**n and 1 <= r <= n")

    def clipped(table):
        if not all(isfinite(x) for x in table):
            raise ValueError("all utilities must be finite")
        return [max(0.0, min(1.0, float(x))) for x in table]

    a, b = clipped(first), clipped(second)
    if mode == "segment":
        from experiment.algorithms.segment_regret import solve_segment

        decision = solve_segment(a, b, n, r)
    elif mode == "box":
        from experiment.algorithms.box_regret import solve, pair_regret

        box = {i: (min(x, y), max(x, y)) for i, (x, y) in enumerate(zip(a, b))}
        decision = solve(box, n, r, engine="linear")
        mask = decision["selected"][0]
        rival = decision["rivals"][mask]
        _, scores = pair_regret(box, n, mask, rival, witness=True)
        decision["certificate"] = dict(incumbent=mask, challenger=rival, scores=scores)
    else:
        raise ValueError("mode must be segment or box")
    return dict(mode=mode, n=n, r=r, **decision, **profile(decision["risks"], n, r))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "input",
        type=Path,
        help="JSON object with arrays first and second in mask order",
    )
    ap.add_argument("--remove", type=int, default=2)
    ap.add_argument("--mode", choices=["segment", "box"], default="segment")
    args = ap.parse_args()
    data = json.loads(args.input.read_bytes())
    print(
        json.dumps(
            assess(data["first"], data["second"], args.remove, args.mode),
            indent=2,
            allow_nan=False,
        )
    )
