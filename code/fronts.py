"""Pareto fronts, hypervolume, and a limited-query search on integer subset masks."""

from collections.abc import Callable
from math import isfinite
from operator import index
from random import Random


def _check_mask(mask: int, n: int) -> None:
    if n < 1 or index(mask) < 0 or index(mask).bit_length() > n:
        raise ValueError("Require n >= 1 and subset masks within n bits")


def _clip(score: float) -> float:
    if not isfinite(score):
        raise ValueError("Utility must be finite")
    return min(1.0, max(0.0, float(score)))


def _update(best: dict[int, tuple[float, int]], mask: int, score: float) -> None:
    """Record the highest clipped score per size, preferring smaller tied masks."""
    size = mask.bit_count()
    candidate = (_clip(score), -mask)
    if size not in best or candidate > best[size]:
        best[size] = candidate


def _archive(best: dict[int, tuple[float, int]]) -> list[int]:
    masks = []
    high = -1.0
    for size in sorted(best):
        score, negative_mask = best[size]
        if score > high:
            high = score
            masks.append(-negative_mask)
    return masks


def front(scores: dict[int, float], n: int) -> list[int]:
    """One mask per nondominated (size, clipped utility) point in increasing size."""
    _check_mask(0, n)
    best = {}
    for mask, score in scores.items():
        _check_mask(mask, n)
        _update(best, index(mask), score)
    return _archive(best)


def hv(scores: dict[int, float], n: int) -> float:
    """Union area for (size/n, 1 - clipped utility) and reference (1.1, 1.1)."""
    area = 0.0
    previous_loss = 1.1
    for mask in front(scores, n):
        loss = 1.0 - _clip(scores[mask])
        area += (1.1 - mask.bit_count() / n) * (previous_loss - loss)
        previous_loss = loss
    return area


def completion(
    prefix: dict[int, float],
    allowed: int,
    n: int,
    budget: int,
    evaluate: Callable[[int], float],
    seed: int,
) -> dict[int, float]:
    """Complete a query budget using feasible Pareto parents and random exploration.

    All prefix masks count toward the budget and remain eligible for reporting.
    New masks and mutation parents must be subsets of allowed. Each proposal
    explores with probability 1/2 or when there are no parents. Exploration draws
    a uniform size, then a uniform subset of that size. Mutation draws a uniform
    archive member and flips one uniform allowed bit. Duplicates cost no queries.
    Stop at the budget or when the feasible subspace has been fully queried.
    """
    allowed = index(allowed)
    _check_mask(allowed, n)
    if index(budget) < len(prefix):
        raise ValueError("Budget cannot be smaller than the number of prior queries")
    scores = dict(prefix)
    best = {}
    feasible = 0
    for mask, score in scores.items():
        _check_mask(mask, n)
        if index(mask) & ~allowed:
            _clip(score)  # Validate even observations excluded from parent selection.
        else:
            _update(best, index(mask), score)
            feasible += 1

    bits = [1 << j for j in range(n) if allowed & (1 << j)]
    available = (1 << len(bits)) - feasible
    rng = Random(index(seed))
    fallback = allowed
    for _ in range(min(budget - len(prefix), available)):
        parents = _archive(best)
        for _attempt in range(32):
            if not parents or rng.random() < 0.5:
                mask = sum(rng.sample(bits, rng.randrange(len(bits) + 1)))
            else:
                mask = rng.choice(parents) ^ rng.choice(bits)
            if mask not in scores:
                break
        else:
            # Walk descending submasks when near exhaustion. Each rejected
            # submask is skipped permanently, so the walk costs O(budget) total.
            while fallback in scores:
                fallback = (fallback - 1) & allowed
            mask = fallback
        score = evaluate(mask)
        _update(best, mask, score)
        scores[mask] = score
    return scores
