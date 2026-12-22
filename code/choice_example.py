"""Rational counterexamples where independently optimizing each size changes deletion."""

from fractions import Fraction as F
from math import isclose

from box_regret import solve


def enumerate_risks(n, a):
    """Keep two features. The only uncertain model is {3}, with score x in [0,1].

    Every budget maximum is one of 0, a, x, 1. Every pairwise gap is affine
    between adjacent breakpoints 0, a, 1. Their endpoints suffice even for
    the adversary required to use the same score at all budgets.
    """
    deletions = [d for d in range(1 << n) if d.bit_count() == n - 2]
    by_point = []
    for x in (0, a, 1):
        scores = {0: 0, 1: a, 4: x, 6: 1}
        rows = {}
        for d in deletions:
            feasible = [(m.bit_count(), v) for m, v in scores.items() if not m & d]
            rows[d] = [
                (F(1, n) if j < n else F(1, 10))
                * max(v for size, v in feasible if size <= j)
                for j in range(n + 1)
            ]
        by_point.append(rows)
    exact, relaxed = {}, {}
    for d in deletions:
        exact[d] = max(
            sum(rows[c]) - sum(rows[d]) for rows in by_point for c in deletions
        )
        relaxed[d] = max(
            sum(max(rows[c][j] - rows[d][j] for rows in by_point) for j in range(n + 1))
            for c in deletions
        )
    return exact, relaxed


def main():
    for n, a, scale, best, other in ((3, F(2, 3), 90, 1, 2), (4, F(4, 5), 100, 9, 10)):
        exact, relaxed = enumerate_risks(n, a)
        assert [d for d in exact if exact[d] == min(exact.values())] == [best]
        assert [d for d in relaxed if relaxed[d] == min(relaxed.values())] == [other]
        box = {0: (0, 0), 1: (float(a), float(a)), 4: (0, 1), 6: (1, 1)}
        for engine in ("dp", "linear"):
            result = solve(box, n, n - 2, engine=engine)
            for key, risks in (("risks", exact), ("relaxed", relaxed)):
                assert all(
                    isclose(result[key][d], v, abs_tol=1e-12) for d, v in risks.items()
                )
            assert result["selected"] == [best]
            assert result["relaxed_selected"] == [other]
        print(f"n={n}  a={a}  scale={scale}")
        print("deletion mask   exact   per-size relaxation")
        for d in exact:
            print(d, scale * exact[d], scale * relaxed[d])


if __name__ == "__main__":
    main()
