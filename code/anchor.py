"""Budgeted forward search and MinPI on a fixed collection of greedy contexts."""

from random import Random

FILTERS = ("f_score", "mi", "ridge_coef", "extra_trees")
VARIANTS = ("anchor", "no_penalty", "single_quota", "max_drop")
METHODS = ("plain", "minpi", *FILTERS, "sfs", *VARIANTS)


def clip(x):
    return min(1.0, max(0.0, float(x)))


def harmful_width(edges):
    """Exact length of the union of (U_after, U_before] over downward edges."""
    end = area = 0.0
    for low, high in sorted((clip(b), clip(a)) for a, b in edges if b < a):
        area += max(0.0, high - max(low, end))
        end = max(end, high)
    return area


def order_by_risk(histories, mode, quota):
    """Order remaining candidates by last incremental utility minus downside."""

    def score(i):
        pairs = histories[i]
        a, b = pairs[-1]
        gain = clip(b) - clip(a)
        if mode == "anchor":
            penalty = harmful_width(pairs)
        elif mode == "no_penalty":
            penalty = 0.0
        elif mode == "single_quota":
            penalty = float(any(y < quota <= x for x, y in pairs))
        elif mode == "max_drop":
            penalty = max(0.0, max(clip(x) - clip(y) for x, y in pairs))
        else:
            raise ValueError(mode)
        return (penalty - gain, i)

    return sorted(histories, key=score)


def nested(order, evaluate, initial=None, parent=0):
    """Score the prefix chain, retaining all previously paid queries."""
    scores = {} if initial is None else dict(initial)
    if parent not in scores:
        scores[parent] = evaluate(parent)
    for i in order:
        if parent & (1 << i):
            raise ValueError("repeated group")
        parent |= 1 << i
        if parent not in scores:
            scores[parent] = evaluate(parent)
    return scores


def anchor_seeds(n, evaluate):
    """Build four complete neighborhoods and branch off from the fourth one."""
    if n < 4:
        raise ValueError("expected at least four groups")
    full = (1 << n) - 1
    scores = {m: evaluate(m) for m in (0, full)}
    current = 0
    anchors = []
    histories = {}
    for depth in range(4):
        anchors.append(current)
        candidates = [i for i in range(n) if not (current >> i) & 1]
        for i in candidates:
            child = current | (1 << i)
            if child not in scores:
                scores[child] = evaluate(child)
            histories.setdefault(i, []).append((scores[current], scores[child]))
        if depth < 3:
            best = max(candidates, key=lambda i: (scores[current | (1 << i)], -i))
            current |= 1 << best
            del histories[best]
    orders = {m: order_by_risk(histories, m, 0.95 * scores[full]) for m in VARIANTS}
    branches = {
        m: nested(order, evaluate, scores, current) for m, order in orders.items()
    }
    record = dict(
        anchors=anchors,
        orders=orders,
        initial=len(scores),
        widths={str(i): harmful_width(v) for i, v in histories.items()},
    )
    return branches, record


def forward(n, evaluate, budget, seed):
    """Sequential forward selection. Evaluate complete layers, then a random final prefix."""
    full = (1 << n) - 1
    scores = {m: evaluate(m) for m in (0, full)}
    rng = Random(seed)
    current = 0
    while current != full:
        candidates = [current | (1 << i) for i in range(n) if not (current >> i) & 1]
        if len(scores) + len(candidates) > budget:
            rng.shuffle(candidates)
        for m in candidates:
            if m not in scores:
                if len(scores) == budget:
                    return scores
                scores[m] = evaluate(m)
        current = max(candidates, key=lambda m: (scores[m], -m))
    return scores
