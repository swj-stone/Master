"""Audit conditional nomination and deletion bounds against frozen dispatch data.

Run from Icomp with Python 3.10+ and the standard library. No fitting or test
selection is performed. All policies are those recorded on validation.
"""

import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1] / "analysis"
DATA = ROOT / "dispatch"
OUTPUT = ROOT / "review" / "transfer"
EPS = 1e-12
W = 7 / 8 + 0.1
PAIRS = list(combinations(range(8), 2))


def costs(risks, n):
    """R keys are unordered pairs. Rows are nominees, columns are first withdrawals."""
    m = [min(x for pair, x in risks.items() if h in pair) for h in range(n)]
    return [
        max(risks[tuple(sorted((i, h)))] - m[h] for h in range(n) if h != i)
        for i in range(n)
    ]


def example_risks(u, v):
    """Exact locked-menu risks divided by W for singleton-only examples.

    Deleting two groups leaves one or two singleton models. For each deletion
    we use both limits of the validation crossing, plus the two endpoints.
    Every non-singleton score is zero.
    """
    n = len(u[0])

    def values(lines, t):
        return [(1 - t) * a + t * b for a, b in zip(*lines, strict=True)]

    risks = {}
    for pair in combinations(range(n), 2):
        keep = sorted(set(range(n)) - set(pair))
        cuts = [F(0), F(1)]
        if len(keep) == 2:
            i, j = keep
            p, q = (a[i] - a[j] for a in u)
            if p * q < 0:
                cuts.insert(1, p / (p - q))
        losses = []
        for left, right in zip(cuts, cuts[1:]):
            mid = values(u, (left + right) / 2)
            chosen = max(keep, key=mid.__getitem__)
            for t in (left, right):
                y = values(v, t)
                losses.append(max(y) - y[chosen])
        risks[pair] = max(losses)
    return risks


def exact_examples():
    # Additive utility. At every positive budget only one group survives.
    a = (F(1, 10), F(3, 10), F(6, 10))
    r = {(i, j): max(a) - a[3 - i - j] for i, j in combinations(range(3), 2)}
    initial = min(x for pair, x in r.items() if 1 in pair) - min(r.values())
    assert list(r.values()) == [0, F(3, 10), F(1, 2)]
    assert initial == 0 and costs(r, 3)[1] - initial == F(1, 5)

    # Deletion: at epsilon=0 choose the worse of two tied validation optima.
    # For epsilon>0 keeping group 2 is uniquely optimal. The exact excess is
    # 4 delta - 2 epsilon, converging to 4 delta as epsilon decreases to zero.
    delta = F(1, 8)
    keep2 = (0, 2)
    for e in (F(0), F(1, 20), F(1, 200), F(1, 20000)):
        u = [(F(3, 4), F(1, 4) + e, 0), (F(1, 4), F(3, 4) + e, 0)]
        v = [(x + delta, y - delta, z) for x, y, z in u]
        ru, loss = example_risks(u, u), example_risks(u, v)
        winners = {p for p, x in ru.items() if x == min(ru.values())}
        assert winners == ({keep2} if e else {keep2, (1, 2)})
        assert loss[keep2] - min(loss.values()) == 4 * delta - 2 * e

    # Nomination: the two risk differences can move in opposite directions.
    # With the adverse tie choice, the worst excess reaches 8 delta.
    base = [(9, 2, 8, 6), (2, 9, 6, 8)]
    shift = [(1, -1, -1, -1), (1, -1, 1, 1)]

    def table(x):
        return [
            [F(y, 10) + x * s for y, s in zip(row, direction, strict=True)]
            for row, direction in zip(base, shift, strict=True)
        ]

    delta = F(1, 200)
    for e in (F(0), F(1, 500), F(1, 50000)):
        u, v = table(-e), table(delta - e)
        c, updated = costs(example_risks(u, u), 4), costs(example_risks(u, v), 4)
        assert c[0] == min(c) and c.count(min(c)) == (1 if e else 4)
        assert updated[0] - min(updated) == 8 * (delta - e)
    return {"additive_jump_over_W": "1/5", "deletion_factor": 4, "nomination_factor": 8}


def panel(u, v, plan, outcomes):
    delta = max(
        abs(x - y)
        for end in ("first", "second")
        for x, y in zip(u[end], v[end], strict=True)
    )
    assert abs(delta - outcomes["delta"]) < EPS
    masks = {(i, j): str((1 << i) | (1 << j)) for i, j in PAIRS}
    assert set(masks.values()) == set(plan["risks"]) == set(outcomes["by_mask"])
    r = {pair: plan["risks"][mask] for pair, mask in masks.items()}
    loss = {pair: outcomes["by_mask"][mask]["policy"] for pair, mask in masks.items()}
    errs = [loss[p] - r[p] for p in PAIRS]
    omega = max(errs) - min(errs)
    assert max(map(abs, errs)) <= 2 * W * delta + EPS
    assert omega <= 4 * W * delta + EPS
    assert abs(omega - outcomes["stability"]["policy"]["oscillation"]) < EPS

    chosen = [p for p in PAIRS if r[p] <= min(r.values()) + EPS]
    assert {int(masks[p]) for p in chosen} == set(plan["chosen"]["segment"])
    achieved = [loss[p] for p in chosen]
    assert abs(fmean(achieved) - outcomes["metrics"]["segment"]["policy"]) < EPS
    deletion = [x - min(loss.values()) for x in achieved]
    assert max(deletion) <= omega + EPS

    train, test = costs(r, 8), costs(loss, 8)
    nominees = [i for i, x in enumerate(train) if x <= min(train) + EPS]
    assert nominees == plan["backups"]["p1"]
    assert max(abs(x - y) for x, y in zip(train, test, strict=True)) <= omega + EPS
    reached = [test[i] for i in nominees]
    assert abs(fmean(reached) - outcomes["backup"]["p1"]["policy"]) < EPS
    backup = [x - min(test) for x in reached]
    assert max(backup) <= 2 * omega + EPS
    return dict(
        delta=delta,
        max_abs_error=max(map(abs, errs)),
        two_W_delta=2 * W * delta,
        deletion_excess=fmean(deletion),
        omega=omega,
        four_W_delta=4 * W * delta,
        nomination_excess=fmean(backup),
        two_omega=2 * omega,
        eight_W_delta=8 * W * delta,
    )


def run():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification.")
    examples = exact_examples()
    manifest = json.loads((DATA / "evidence.json").read_bytes())

    def read(name):
        raw = (DATA / name).read_bytes()
        assert sha256(raw).hexdigest() == manifest[name], name
        return json.loads(raw)

    rows = []
    locked = read("lock.json")
    assert len(locked) == 50
    for name, digest in sorted(locked.items()):
        paths = [
            f"{part}/{name}"
            for part in ("validation", "external", "decisions", "outcomes")
        ]
        u, v, plan, out = records = list(map(read, paths))
        assert plan["validation"] == manifest[paths[0]]
        assert out["external"] == manifest[paths[1]]
        assert digest == out["decision"] == manifest[paths[2]]
        assert len({(x["dataset"], x["fold"]) for x in records}) == 1
        for regime in ("pc", "random"):
            result = panel(*(x["regimes"][regime] for x in (u, v, plan, out)))
            rows.append(
                dict(
                    dataset=plan["dataset"], fold=plan["fold"], regime=regime, **result
                )
            )

    means = {}
    for regime in ("pc", "random"):
        tasks = {}
        for row in rows:
            if row["regime"] == regime:
                tasks.setdefault(row["dataset"], []).append(row)
        assert len(tasks) == 10
        assert all(
            sorted(x["fold"] for x in t) == list(range(5)) for t in tasks.values()
        )
        means[regime] = {
            k: fmean(fmean(x[k] for x in t) for t in tasks.values()) for k in result
        }
    summary = dict(
        panels=len(rows),
        pairs_checked=len(rows) * len(PAIRS),
        weight=W,
        tolerance=EPS,
        exact_examples=examples,
        means=means,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "panels.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    payload = json.dumps(summary, indent=2) + "\n"
    (OUTPUT / "means.json").write_bytes(payload.encode())
    print(payload, end="")


if __name__ == "__main__":
    run()
