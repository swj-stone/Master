"""Exact and sampled edges of the threshold game. Feature 0 is the least significant bit."""

from itertools import combinations
from math import comb, fsum
from random import Random


def exact_edges(n):
    return [[s for s in range(1 << n) if not s & (1 << i)] for i in range(n)]


def paths(n, draws, seed):
    """One uniform permutation provides one predecessor for EVERY feature."""
    rng = Random(seed)
    by_feature = [[] for _ in range(n)]
    for _ in range(draws):
        mask = 0
        for i in rng.sample(range(n), n):
            by_feature[i].append(mask)
            mask |= 1 << i
    return by_feature


def edge_masks(edges):
    return sorted(
        {m for i, masks in enumerate(edges) for s in masks for m in (s, s | (1 << i))}
    )


def evaluate_game(scores, edges, alpha, exact):
    """Discovery only. Return a deterministic, largest-slack witness for each flagged bit."""
    n = len(edges)
    full = (1 << n) - 1
    if scores[full] <= 0 or not 0 < alpha <= 1:
        raise ValueError(
            "relative quota needs positive full utility and 0 < alpha <= 1"
        )
    quota = alpha * scores[full]
    features = []
    for i, masks in enumerate(edges):
        bit = 1 << i
        before = [scores[s] for s in masks]
        after = [scores[s | bit] for s in masks]
        marginals = [b - a for a, b in zip(before, after)]
        changes = [int(b >= quota) - int(a >= quota) for a, b in zip(before, after)]
        hits = [j for j, d in enumerate(changes) if d == -1]
        weights = (
            [1 / (n * comb(n - 1, s.bit_count())) for s in masks]
            if exact
            else [1 / len(masks)] * len(masks)
        )
        row = dict(
            i=i,
            minpi=min(changes),
            min_delta=min(marginals),
            shapley=fsum(x * w for x, w in zip(marginals, weights)),
            hits=len(hits),
        )
        if exact:
            row.update(
                banzhaf=fsum(marginals) / len(masks),
                loo=scores[full] - scores[full ^ bit],
                permutation_mass=fsum(weights[j] for j in hits),
                uniform_mass=len(hits) / len(masks),
            )
        if hits:

            def slack(j):
                return min(before[j] - quota, quota - after[j])

            j = max(hits, key=lambda x: (slack(x), -masks[x]))
            row.update(
                witness=masks[j], before=before[j], after=after[j], slack=slack(j)
            )
        features.append(row)
    return dict(alpha=alpha, quota=quota, features=features)


def check_witnesses(game, gate_score):
    """Post-selection diagnostic only. Do not change the proposed masks."""
    full = (1 << len(game["features"])) - 1
    baseline = gate_score(full)
    quota = game["alpha"] * baseline if baseline > 0 else None
    game["gate_quota"] = quota
    for f in game["features"]:
        if f["minpi"] == -1:
            s = f["witness"]
            a, b = gate_score(s), gate_score(s | (1 << f["i"]))
            f.update(
                gate_before=a,
                gate_after=b,
                repeats=(a >= quota > b) if quota is not None else None,
            )


def recommendations(game, exact, seed):
    """Return retained masks. Match raw k, before any method sees the gate."""
    features = game["features"]
    n = len(features)
    full = (1 << n) - 1
    harmful = [f["i"] for f in features if f["minpi"] == -1]
    k = len(harmful)

    def retained(removed):
        return full ^ sum(1 << i for i in removed)

    yield "minpi", retained(harmful)
    for score in (
        ["min_delta", "shapley", "banzhaf", "loo"]
        if exact
        else ["min_delta", "shapley"]
    ):
        ranking = sorted(range(n), key=lambda i: (features[i][score], i))
        yield score, retained(ranking[:k])
    samples = combinations(range(n), k) if exact else [Random(seed).sample(range(n), k)]
    for draw in samples:
        yield "random", retained(draw)


def decision(method, candidate, n, eps, gate_score):
    full = (1 << n) - 1
    change = gate_score(candidate) - gate_score(full)
    selected = candidate if change >= -eps else full
    return dict(
        method=method,
        raw=candidate,
        gate_delta=change,
        kept=selected,
        proposed=n - candidate.bit_count(),
        removed=n - selected.bit_count(),
    )
