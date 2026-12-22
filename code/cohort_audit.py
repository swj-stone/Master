"""Independent decision and external-risk replay from stored cohort scores.

From Icomp run ../venv/Scripts/python.exe -B code/cohort_audit.py.
Only the paired tables are inputs. No study implementations are imported.
"""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from math import comb, fsum
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "analysis" / "cohorts"
DATA = (
    "spambase",
    "madelon",
    "isolet",
    "gisette",
    "credit_card_fraud",
    "abalone",
    "breast_cancer",
    "wine",
    "diabetes",
    "digits",
)
REGIMES = ("hard", "soft", "iid")
EPS = 1e-12
BITS = tuple(1 << i for i in range(8))
PAIRS = tuple(d for d in range(256) if d.bit_count() == 2)
WEIGHTS = (1 / 8,) * 8 + (0.1,)
MARGINALS = ("minpi", "min_delta", "shapley", "banzhaf")


def require(ok, *info):
    if not ok:
        raise ValueError(info)


@lru_cache(maxsize=2)
def layout(actions):
    keep = np.array([[m for m in range(256) if not m & d] for d in actions])
    size = np.array([m.bit_count() for m in range(256)])[keep]
    compare = size[:, :, None] >= size[:, None, :]
    layers = [keep[size <= j].reshape(len(actions), -1) for j in range(9)]
    return keep, compare, layers


def segment(raw, actions=PAIRS):
    """Intersect the linear constraints for each model to win at its own size.

    At every switch of a budget envelope, the larger of the two tied masks
    also wins at its own size. The comparison with the smaller mask forces an
    endpoint of that winning interval. Checking the union of all boundaries
    therefore partitions every envelope into affine pieces, including ties
    at t=0 or t=1. Identical lines impose no constraint.
    """
    first, second = np.clip(raw, 0, 1)
    keep, compare, layers = layout(actions)
    x, y = first[keep], second[keep]
    a = x[:, :, None] - x[:, None, :]
    b = y[:, :, None] - y[:, None, :]
    # (1-t)a + tb >= 0. Reject strict losses at both ends. For a strict
    # loss at just one end the root is a lower or upper bound, respectively.
    impossible = np.any(compare & (a < 0) & (b < 0), axis=2)
    switch = compare & ((a < 0) != (b < 0))
    roots = np.divide(a, a - b, out=np.zeros_like(a), where=switch)
    left = np.where(a < 0, roots, 0).max(axis=2)
    right = np.where(switch & (b < 0), roots, 1).min(axis=2)
    active = ~impossible & (left <= right + EPS)
    times = np.unique(np.r_[0.0, left[active], 0.5, right[active], 1.0])
    scores = first[:, None] * (1 - times) + second[:, None] * times
    payoff = sum(
        w * scores[masks].max(axis=1) for w, masks in zip(WEIGHTS, layers, strict=True)
    )
    regrets = payoff.max(axis=0) - payoff
    return (
        regrets.max(axis=1),
        regrets[:, [0, -1]].max(axis=1),
        regrets[:, np.searchsorted(times, 0.5)],
        len(times),
    )


@lru_cache(maxsize=1)
def box_layout():
    """Index every directed action pair at every model size."""
    b, c = np.array(list(permutations(PAIRS, 2))).T
    m = np.arange(256)
    size = np.array([int(s).bit_count() for s in m])
    b_ok = (b[:, None] & m) == 0
    c_ok = (c[:, None] & m) == 0
    groups = []
    for valid in (c_ok & ~b_ok, b_ok & ~c_ok, b_ok & c_ok):
        layers = []
        for j in range(7):
            row, col = np.nonzero(valid & (size == j))
            count = np.bincount(row, minlength=len(b))
            lane = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
            padded = np.full((len(b), max(1, max(count))), 256)
            padded[row, lane] = col
            layers.append(padded)
        groups.append(layers)
    return groups


def box_risks(raw):
    """Unpruned backwards recursion over the incoming shared running maximum.

    The shared maximum at each exact size has its own attainable interval.
    Piecewise-linear cells have vertices on interval endpoints or exclusive
    envelope values. Include all these levels in each directed comparison.
    """
    lo, hi = np.sort(np.clip(raw, 0, 1), axis=0)
    challenger, incumbent, shared = box_layout()

    def by_size(scores, masks):
        values = np.append(scores, 0.0)
        return np.array([values[ids].max(axis=1) for ids in masks])

    a = np.maximum.accumulate(by_size(hi, challenger), axis=0)
    b = np.maximum.accumulate(by_size(lo, incumbent), axis=0)
    lower, upper = by_size(lo, shared), by_size(hi, shared)
    z = np.sort(np.vstack([a, b, lower, upper]).T, axis=1)
    require((z[:, 0] == 0).all(), "missing zero state")
    continuation = np.zeros_like(z)
    for j in reversed(range(7)):
        delta = np.maximum(z, a[j, :, None]) - np.maximum(z, b[j, :, None])
        value = continuation + (WEIGHTS[j] if j < 6 else sum(WEIGHTS[6:])) * delta
        stay = np.where(z >= lower[j, :, None], value, -np.inf)
        choose = np.where(z <= upper[j, :, None], stay, -np.inf)
        best_higher = np.maximum.accumulate(choose[:, ::-1], axis=1)[:, ::-1]
        continuation = np.maximum(stay, best_higher)
    return np.maximum(0, continuation[:, 0].reshape(28, 27).max(axis=1))


def minima(costs):
    threshold = min(costs) + EPS
    return [d for d, score in zip(PAIRS, costs, strict=True) if score <= threshold]


def sums(scores):
    return [fsum(s for i, s in zip(BITS, scores, strict=True) if d & i) for d in PAIRS]


def marginal_choices(raw):
    """Average raw scores before computing any threshold or continuous edge."""
    u = raw.mean(axis=0).tolist()
    winning = [int(v >= 0.95 * u[255]) for v in u]
    cols = []
    for i in BITS:
        masks = [m for m in range(256) if not m & i]
        diff = [u[m + i] - u[m] for m in masks]
        shap = fsum(
            v / (8 * comb(7, m.bit_count())) for m, v in zip(masks, diff, strict=True)
        )
        cols.append(
            (
                min(winning[m + i] - winning[m] for m in masks),
                min(diff),
                shap,
                fsum(diff) / 128,
            )
        )
    return {
        key: minima(sums(scores))
        for key, scores in zip(MARGINALS, zip(*cols, strict=True), strict=True)
    }


def decisions(raw, result):
    risks, ends, center, _ = result
    choices = marginal_choices(raw)
    single = segment(raw, BITS)[0]
    box = box_risks(raw)
    require(np.all(risks <= box + EPS), "segment exceeds box")
    choices.update(
        joint=minima(center),
        two_views=minima(ends),
        segment=minima(risks),
        coupled=minima(box),
        single=minima(sums(single)),
    )
    return choices, single, box


def compare_vector(table, ids, values, field, errors):
    require(set(table) == {str(d) for d in ids}, "incomplete table", field)
    for d, actual in zip(ids, values, strict=True):
        err = abs(float(table[str(d)]) - float(actual))
        require(err <= EPS, field, d, table[str(d)], actual)
        errors[field] = max(errors.get(field, 0.0), err)


def check_game(source, saved, validation, counts, errors):
    raw = np.asarray([source["first"], source["second"]], dtype=float)
    require(raw.shape == (2, 256) and np.isfinite(raw).all(), "bad scores")
    result = segment(raw)
    kind = "validation" if validation else "test"
    compare_vector(saved["risks"], PAIRS, result[0], kind, errors)
    if "witnesses" in saved:
        t = np.array([saved["witnesses"][str(d)] for d in PAIRS])
        require(np.all((t >= 0) & (t <= 1)), "witness outside segment")
        x, y = np.clip(raw, 0, 1)
        scores = x[:, None] * (1 - t) + y[:, None] * t
        layers = layout(PAIRS)[2]
        area = sum(
            w * scores[m].max(axis=1) for w, m in zip(WEIGHTS, layers, strict=True)
        )
        compare_vector(
            saved["risks"],
            PAIRS,
            area.max(axis=0) - area.diagonal(),
            kind + "_attained",
            errors,
        )
        counts[kind + "_witnesses"] += len(PAIRS)
    counts[kind + "_risks"] += len(PAIRS)
    counts[kind + "_games"] += 1
    counts["grid_points"] += result[3]
    if validation:
        choices, single, box = decisions(raw, result)
        for key, ids, values in (("singleton", BITS, single), ("box", PAIRS, box)):
            if key in saved:
                compare_vector(saved[key], ids, values, key, errors)
                counts[key + "_risks"] += len(ids)
        for method, expected in choices.items():
            chosen = saved["chosen"][method]
            require(
                all(type(d) is int for d in chosen) and sorted(chosen) == expected,
                "choice",
                method,
                chosen,
                expected,
            )
            counts["choices_" + method] += 1


def unique_keys(items):
    require(len(items) == len(dict(items)), "duplicate JSON field")
    return dict(items)


def audit(root):
    names = {f"{name}-{f}.json": (name, f) for name in DATA for f in range(5)}
    folders = ("validation", "decisions", "external", "outcomes")
    counts, errors = Counter(), {}
    digest = sha256()
    lock_path = root / "decisions.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_bytes(), object_pairs_hook=unique_keys)
        require(set(lock) == names.keys(), "decision lock coverage")
    else:
        lock = None
    for folder in folders:
        files = {p.name for p in (root / folder).glob("*.json")}
        require(
            files == names.keys(), folder, "unexpected or missing", files ^ names.keys()
        )
    for filename, (name, fold) in sorted(names.items()):
        tables, hashes = {}, {}
        for folder in folders:
            payload = (root / folder / filename).read_bytes()
            hashes[folder] = sha256(payload).hexdigest()
            digest.update(f"{folder}/{filename}\n".encode() + sha256(payload).digest())
            doc = json.loads(payload, object_pairs_hook=unique_keys)
            require((doc["dataset"], doc["fold"]) == (name, fold), folder, filename)
            tables[folder] = doc["regimes"]
            require(set(tables[folder]) == set(REGIMES), folder, filename, "regimes")
            if lock is not None and folder == "decisions":
                require(
                    lock[filename] == hashes[folder]
                    and doc["validation"] == hashes["validation"],
                    filename,
                    "validation or decision hash",
                )
                counts["locked_decisions"] += 1
            if lock is not None and folder == "outcomes":
                require(
                    doc["decision"] == hashes["decisions"]
                    and doc["external"] == hashes["external"],
                    filename,
                    "test or decision hash",
                )
                counts["linked_outcomes"] += 1
        for regime in REGIMES:
            for src, dest in (("validation", "decisions"), ("external", "outcomes")):
                try:
                    source = tables[src][regime]
                    if regime == "iid" and src == "external":
                        require(
                            source["first"] == source["second"], "inhomogeneous control"
                        )
                    check_game(
                        source,
                        tables[dest][regime],
                        src == "validation",
                        counts,
                        errors,
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError((filename, regime, src, str(exc))) from exc
            counts[regime + "_pairs"] += 1
    return dict(
        verified=True,
        tolerance=EPS,
        counts=dict(counts),
        max_abs_error=errors,
        method="Linear winning intervals per mask and all cardinality budgets. "
        "Independent mean-raw marginals and backwards Bellman box replay.",
        scope="Fixed validation and external score tables. No refitting or cohort construction.",
        plan_sha256=sha256((root / "PLAN.md").read_bytes()).hexdigest(),
        input_manifest_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = json.dumps(audit(args.root), indent=2, sort_keys=True, allow_nan=False)
    (args.root / "audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)
