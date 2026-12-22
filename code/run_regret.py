"""Stage 1. Compute decisions and lock the hash of each validation input."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from anchor import clip
from box_regret import Comparison, EPS, solve
from fronts import hv
from linear_gap import gap
from regret_controls import controls

OUT = Path(__file__).resolve().parents[1] / "analysis" / "regret"


def write(path, doc):
    raw = (json.dumps(doc, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def intervals(data):
    return {
        s: tuple(sorted((clip(a), clip(b))))
        for s, (a, b) in enumerate(zip(data["first"], data["second"], strict=True))
    }


def decide(path, ranks):
    raw = path.read_bytes()
    data = json.loads(raw)
    n = data["n"]
    name, fold = data["dataset"], data["fold"]
    order = ranks.get((name, fold))
    if path.parent.name == "real":
        assert order and order["labels"] == data["labels"]
    else:
        assert order is None
    chosen = controls(data["first"], data["second"], order and order["orders"])
    box = intervals(data)
    result = solve(box, n, engine="linear")
    chosen["coupled"] = result["selected"]
    chosen["relaxed"] = result["relaxed_selected"]
    comp = Comparison(box, n)
    strict = 0
    maxdiff = err = 0.0
    for b in result["risks"]:
        worst = 0.0
        for c in result["risks"]:
            if b == c:
                continue
            layers = comp.layers(b, c)
            lower, upper = comp.bounds(b, c, layers)
            exact = comp.compare(b, c)
            err = max(err, abs(exact - gap(*layers, comp.w)))
            assert lower - EPS <= exact <= upper + EPS
            worst = max(worst, exact)
            maxdiff = max(maxdiff, upper - exact)
            strict += int(upper > exact + EPS)
        err = max(err, abs(worst - result["risks"][b]))
    assert err < EPS
    b = chosen["coupled"][0]
    c = result["rivals"][b]
    value, witness = comp.compare(b, c, True)
    assert all(lo <= witness[s] <= hi for s, (lo, hi) in box.items())

    def area(d):
        return hv({s: v for s, v in witness.items() if not s & d}, n)

    assert max(abs(value - area(c) + area(b)), abs(value - result["value"])) < EPS
    # A feature's marginal cost of forcing it into the first/second slot.
    costs = []
    for i in range(n):

        def best(mask):
            return min(v for d, v in result["risks"].items() if d & mask == mask)

        first = best(1 << i) - result["value"]
        second = max(
            result["risks"][(1 << i) | (1 << k)] - best(1 << k)
            for k in range(n)
            if k != i
        )
        costs.append([first, second])
    excess = fmean(result["risks"][d] for d in chosen["relaxed"]) - result["value"]
    return dict(
        dataset=name,
        fold=fold,
        task=data["task"],
        source=path.parent.name,
        validation_sha256=sha256(raw).hexdigest(),
        chosen=chosen,
        strict=strict,
        maxdiff=maxdiff,
        err=err,
        excess=excess,
        costs=costs,
        certificate=dict(incumbent=b, challenger=c, scores=witness),
        **result,
    )


if __name__ == "__main__":
    orders = (OUT.parent / "all_metrics" / "orders.json").read_bytes()
    ranks = {(r["dataset"], r["fold"]): r for r in json.loads(orders)}
    plans = OUT / "plans"
    plans.mkdir(exist_ok=True)
    hashes = {}
    for source, count in [("real", 50), ("validation", 200)]:
        paths = sorted((OUT / source).glob("*.json"))
        assert len(paths) == count
        for path in paths:
            doc = decide(path, ranks)
            hashes[path.name] = write(plans / path.name, doc)
        print(source, len(paths), flush=True)
    write(OUT / "lock.json", dict(orders=sha256(orders).hexdigest(), plans=hashes))
