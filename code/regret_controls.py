"""Validation-only controls for removing two out of eight groups.

Each list contains all tied deletion masks with equal probability. A ranking
with its own stable tie rule contributes exactly one mask.
"""

from math import isfinite

from anchor import FILTERS, anchor_seeds, clip
from availability import Archive
from run_index import EPS, N, plan_for

FULL = (1 << N) - 1


def _minimizers(values):
    best = min(values.values())
    return [mask for mask, score in values.items() if score <= best + EPS]


def _fixed_rankings(center, orders):
    """SFS and anchor paths use only the new center. Reuse only fit rankings."""
    current = 0
    for _ in range(N - 2):
        candidates = (i for i in range(N) if not current & (1 << i))
        best = max(candidates, key=lambda i: (center[current | (1 << i)], -i))
        current |= 1 << best
    chosen = {"sfs": [FULL ^ current]}
    _, history = anchor_seeds(N, center.__getitem__)
    # All three prefix groups stay. The last two groups in each tail leave.
    paths = dict(history["orders"])
    if orders is not None:
        for name in FILTERS:
            if sorted(orders[name]) != list(range(N)):
                raise ValueError(f"invalid fit-only ranking for {name}")
            paths[name] = orders[name]
    for name, path in paths.items():
        chosen[name] = [(1 << int(path[-2])) | (1 << int(path[-1]))]
    return chosen


def controls(first, second, orders=None) -> dict[str, list[int]]:
    """Return baseline decisions from two raw score sequences indexed by mask."""
    if len(first) != FULL + 1 or len(second) != FULL + 1:
        raise ValueError("expected two complete eight-group score tables")
    if not all(isfinite(v) for table in (first, second) for v in table):
        raise ValueError("all validation scores must be finite")
    raw = {m: (float(first[m]) + float(second[m])) / 2 for m in range(FULL + 1)}
    baseline = plan_for(raw)["selected"]
    chosen = {
        key: baseline[key]
        for key in (
            "random",
            "minpi",
            "neg_width",
            "min_delta",
            "shapley",
            "banzhaf",
            "loo",
        )
    }
    a, b = ({m: clip(table[m]) for m in raw} for table in (first, second))
    center = {m: (a[m] + b[m]) / 2 for m in raw}
    lower = {m: min(a[m], b[m]) for m in raw}
    pairs = list(Archive(center, N).pairs())
    for key in ("order0", "order1", "bound", "joint"):
        chosen[key] = _minimizers({r["pair"]: r[key] for r in pairs})
    masks = chosen["random"]
    chosen["best6"] = _minimizers({d: -center[FULL ^ d] for d in masks})
    chosen.update(_fixed_rankings(center, orders))

    # Within a table the unconstrained HV is a common offset. Subtracting
    # the best feasible loss gives regret relative to the best two-deletion
    # action, so each view carries its own comparator in the maximum.
    def losses(table):
        archive = Archive(table, N)
        return {d: archive.loss(d) for d in masks}

    left, right = losses(a), losses(b)
    chosen["joint_first"] = _minimizers(left)
    chosen["maximin"] = _minimizers(losses(lower))
    best_a, best_b = min(left.values()), min(right.values())
    chosen["two_views"] = _minimizers(
        {d: max(left[d] - best_a, right[d] - best_b) for d in masks}
    )
    return chosen
