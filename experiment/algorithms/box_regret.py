"""Exact comparison of deletion policies with a single uncertain score per model.

For challenge C versus incumbent B, all C-only masks take upper endpoints,
all B-only masks take lower endpoints. Shared models contribute one controlled
running maximum, constrained by the upper scores available at each exact size.
"""

from itertools import combinations
from math import fsum, isfinite
from operator import index

EPS = 1e-12


def _check(box, n):
    if index(n) < 1 or 0 not in box:
        raise ValueError("require positive dimension and empty model")
    for s, (lo, hi) in box.items():
        if not 0 <= index(s) < 1 << n or not (0 <= lo <= hi <= 1):
            raise ValueError("invalid mask or score interval")


def _prefix(xs):
    x = 0.0
    out = []
    for v in xs:
        x = max(x, v)
        out.append(x)
    return out


def _dp(a, b, h, w, trace=False):
    """Discrete exact DP. Also returns one feasible sequence of layer controls."""
    levels = sorted({0.0, *a, *b, *h})
    neg = -float("inf")
    values = [0.0] + [neg] * (len(levels) - 1)
    parents = []
    for ai, bi, hi, wi in zip(a, b, h, w, strict=True):
        d = 0
        fresh = []
        prev = []
        for k, z in enumerate(levels):
            if values[k] > values[d]:
                d = k
            pr = d if z <= hi else k
            fresh.append(values[pr] + wi * (max(ai, z) - max(bi, z)))
            if trace:
                prev.append(pr)
        values = fresh
        if trace:
            parents.append(prev)
    end = max(range(len(values)), key=values.__getitem__)
    optimum = values[end]
    if not trace:
        return optimum
    controls = []
    for row in reversed(parents):
        pr = row[end]
        controls.append(levels[end] if end != pr else 0.0)
        end = pr
    return optimum, controls[::-1]


class Comparison:
    """Per-archive cache of prefix floors, exclusive ceilings and shared layers."""

    def __init__(self, box, n):
        _check(box, n)
        self.box = box
        self.n = n
        self.w = [1 / n] * n + [0.1]
        self._ceil = {}
        self._floor = {}
        self._bars = {}
        self._index = {}

    def floor(self, c):
        if c not in self._floor:
            lo = [0.0] * (self.n + 1)
            for s, (lower, _) in self.box.items():
                if not s & c:
                    j = s.bit_count()
                    lo[j] = max(lo[j], lower)
            self._floor[c] = _prefix(lo)
        return self._floor[c]

    def ceiling(self, d):
        if d not in self._ceil:
            hi = [0.0] * (self.n + 1)
            for s, (_, u) in self.box.items():
                if not s & d:
                    j = s.bit_count()
                    hi[j] = max(hi[j], u)
            self._ceil[d] = hi
            self._bars[d] = _prefix(hi)
        return self._ceil[d]

    def exclusive(self, c, bit):
        key = (c, bit)
        if key not in self._index:
            hi = [0.0] * (self.n + 1)
            for s, (_, u) in self.box.items():
                if not s & c and s & bit:
                    j = s.bit_count()
                    hi[j] = max(hi[j], u)
            self._index[key] = _prefix(hi)
        return self._index[key]

    def layers(self, b, c):
        if not 0 <= b < 1 << self.n or not 0 <= c < 1 << self.n:
            raise ValueError("invalid deletion")
        ext = b & ~c
        lists = [self.floor(c)]
        while ext:
            bit = ext & -ext
            lists.append(self.exclusive(c, bit))
            ext ^= bit
        a = list(map(max, zip(*lists)))
        return a, self.floor(b), self.ceiling(b | c)

    def compare(self, b, c, witness=False):
        a, y, h = self.layers(b, c)
        if not witness:
            return _dp(a, y, h, self.w)
        value, controls = _dp(a, y, h, self.w, True)
        scores = {}
        for s, (lo, hi) in self.box.items():
            if s & c:
                scores[s] = lo
            elif s & b:
                scores[s] = hi
            else:
                scores[s] = max(lo, min(hi, controls[s.bit_count()]))
        return value, scores

    def bounds(self, b, c, layers):
        a, y, h = layers
        terms = [v - t for v, t in zip(a, y)]
        # z=0 is attainable simultaneously. z in [0,H_prefix] at one size.
        local = [
            max(d, min(0.0, z - t)) for d, z, t in zip(terms, self._bars[b | c], y)
        ]
        return fsum(v * w for v, w in zip(terms, self.w)), fsum(
            v * w for v, w in zip(local, self.w)
        )


def pair_regret(box, n, b, c, witness=False):
    """Signed maximum achievable score of C minus score of B."""
    return Comparison(box, n).compare(b, c, witness)


def minima(scores):
    minimum = min(scores.values())
    return sorted(m for m, v in scores.items() if v <= minimum + EPS)


def solve(box, n, r=2, *, engine="dp"):
    """Return all adversarial risks. Pruning cannot change the mathematical optimum."""
    if not 0 <= index(r) <= n:
        raise ValueError("infeasible deletion count")
    comp = Comparison(box, n)
    if engine == "dp":
        kernel = _dp
    elif engine == "linear":
        from experiment.algorithms.envelope_gap import gap

        kernel = gap
    else:
        raise ValueError("unknown kernel")
    candidates = sorted(
        sum(1 << i for i in subset) for subset in combinations(range(n), r)
    )
    risks, relaxed, rivals = {}, {}, {}
    calls = 0
    for b in candidates:
        challengers = []
        best, adv = 0.0, b
        high = 0.0
        for c in candidates:
            if c == b:
                continue
            layers = comp.layers(b, c)
            lo, hi = comp.bounds(b, c, layers)
            if lo > best:
                best, adv = lo, c
            high = max(high, hi)
            challengers.append((hi, c, layers))
        for hi, c, layers in sorted(challengers, reverse=True):
            if hi <= best:
                break
            calls += 1
            val = kernel(*layers, comp.w)
            if not isfinite(val) or val > hi + EPS:
                raise ArithmeticError("violated envelope bound")
            if val > best:
                best, adv = val, c
        risks[b], rivals[b], relaxed[b] = best, adv, high
    return dict(
        value=min(risks.values()),
        selected=minima(risks),
        risks=risks,
        rivals=rivals,
        relaxed=relaxed,
        relaxed_selected=minima(relaxed),
        calls=calls,
        total=len(candidates) * (len(candidates) - 1),
    )
