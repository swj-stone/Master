"""Validation-only menus and a one-sided exact sweep of external regret.

Menus cover all budgets simultaneously. Store rational starts using the exact
binary values sent by the caller, so a switch shared by two budgets never
creates a spurious intermediate policy. The last budget includes the tail.
"""

from fractions import Fraction
from math import isfinite

import numpy as np

from segment import _layout


def _inputs(a, b):
    x = np.asarray([a, b], dtype=float)
    if x.shape != (2, 256) or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("two complete clipped eight-group tables required")
    return x


def _lines(order, vals, budget):
    chain = []
    for m in order:
        if m.bit_count() > budget:
            continue
        x, y = vals[m]
        if chain and (x == chain[-1][0] or y <= chain[-1][1]):
            continue
        start = Fraction(0)
        while chain:
            a, b, prev, _ = chain[-1]
            start = Fraction(a - x, (a - x) + (y - b))
            if start > prev:
                break
            chain.pop()
        chain.append((x, y, start if chain else Fraction(0), m))
    return [(t, m) for _, _, t, m in chain]


def freeze(a, b):
    """Freeze the budget policies on all 28 deletions before seeing any test scores."""
    raw = _inputs(a, b).tolist()
    ratios = [x.as_integer_ratio() for row in raw for x in row]
    scale = max(y for _, y in ratios)
    z = [x * (scale // y) for x, y in ratios]
    vals = list(zip(z[:256], z[256:]))
    full = sorted(
        range(256), key=lambda i: (-vals[i][0], -vals[i][1], i.bit_count(), i)
    )
    output = {}
    for d in _layout(8, 2)[0]:
        order = [m for m in full if not m & d]
        switches = {}
        for j in range(7):
            for t, m in _lines(order, vals, j):
                switches.setdefault(t, []).append((j, m))
        active = [0] * 7
        policy = []
        for t, updates in sorted(switches.items()):
            for j, m in updates:
                active[j] = m
            policy.append([t.numerator, t.denominator, active.copy()])
        output[d] = policy
    return output


def evaluate(menus, test_a, test_b):
    """Use locked menu indices. Test maximization appears in the common benchmark."""
    x, y = _inputs(test_a, test_b)
    ds, masks, starts, weights = _layout(8, 2)
    cases = []
    offsets = []
    for d in ds:
        steps = menus[d] if d in menus else menus[str(d)]
        chosen = None
        start = len(cases)
        for i, (num, den, models) in enumerate(steps):
            lo = num / den
            hi = steps[i + 1][0] / steps[i + 1][1] if i + 1 < len(steps) else 1.0
            if 2 * num <= den:
                chosen = models
            cases.extend(((lo, models, "right"), (hi, models, "left")))
        offsets.append((start, len(cases)))
        cases.extend(
            [(0.0, chosen, "fixed"), (1.0, chosen, "fixed"), (0.5, chosen, "mid")]
        )
    ts, models, sides = zip(*cases)
    times, ids = np.unique(ts, return_inverse=True)
    grid = (1 - times[:, None]) * x + times[:, None] * y
    oracle = np.empty(len(times))
    for pos in range(0, len(times), 256):
        block = grid[pos : pos + 256]
        scores = np.maximum.reduceat(block[:, masks], starts, axis=2)
        oracle[pos : pos + len(block)] = (
            (np.maximum.accumulate(scores, axis=2) * weights).sum(axis=2).max(axis=1)
        )
    deployed = (grid[ids[:, None], np.asarray(models)] * weights).sum(axis=1)
    loss = oracle[ids] - deployed
    out = {}
    for d, (lo, hi) in zip(ds, offsets, strict=True):
        witness = lo + int(loss[lo:hi].argmax())
        policy = float(loss[witness])
        fixed = float(loss[hi : hi + 2].max())
        mid = float(loss[hi + 2])
        if not (isfinite(policy) and -1e-12 <= mid <= min(policy, fixed) + 1e-12):
            raise ArithmeticError("invalid budget menu")
        out[d] = dict(
            policy=policy,
            fixed=fixed,
            mid=mid,
            t=ts[witness],
            side=sides[witness],
            start=float(loss[lo]),
            end=float(loss[hi - 1]),
        )
    return out
