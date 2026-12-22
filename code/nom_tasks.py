"""Replicate the backup decision on four extra tasks. 'audit' needs no raw data."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import distribution
from io import StringIO
import json
from pathlib import Path
from statistics import fmean

import cohort_fit as fit  # limit numerical threads before importing NumPy
import dispatch_fit
import dispatch_score
import dispatch_study
import numpy as np
import panels
import review_ties
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1] / "analysis" / "nomination"
PLAN = "a8456c51b0f9f30a08553a4c90835f7911a20ade493253f0cac08f47d182772e"
TASKS = {
    "anes96": (
        "binary",
        "36e55a0d7ca0c86304c1868d4201f302d2042dc078ba9d748b6e98f6ddbd5267",
    ),
    "fair": (
        "binary",
        "102c76c3febbbe898e0fd203e2d5f8e1cdecd53875d56912eca351c8b865bde8",
    ),
    "randhie": (
        "regression",
        "7ee0d2dea0ca8ecfcfbb02c31d63a88abe632318f5a110d638d6a035f4827f91",
    ),
    "star98": (
        "regression",
        "b8123702bf990a01d9d4984e5e0449d3ea9aaa420d04cafb039d85b10a272cf1",
    ),
}
METHODS = dict(
    initial="p0",
    banzhaf_tie="p0_banzhaf",
    restricted="p0_p1",
    unrestricted="p1",
    mean="mean",
    center="center",
    uniform="uniform",
)
PAIRS = (
    ("restricted", "initial"),
    ("unrestricted", "restricted"),
    ("unrestricted", "initial"),
    ("unrestricted", "mean"),
)
REGIMES = ("pc", "random")
METRICS = dict(L="policy", Rv="oracle")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n").encode()


def frozen(path, raw, create):
    """Create once in a fresh directory. Existing evidence must reproduce."""
    if create and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    require(path.read_bytes() == raw, f"changed artifact {path}")
    return digest(raw)


def load(name):
    import pandas as pd

    dist = distribution("statsmodels")
    file = dist.locate_file(f"statsmodels/datasets/{name}/{name}.csv")
    task, key = TASKS[name]
    require(digest(file.read_bytes()) == key, f"statsmodels input changed: {name}")
    if name == "anes96":
        X = pd.read_csv(file, sep="\t", quotechar="'")
        y = X.pop("vote")
    elif name == "fair":
        X = pd.read_csv(file)
        y = (X.pop("affairs") > 0).astype(int)
    elif name == "randhie":
        X = pd.read_csv(file)
        y = X.pop("mdvis")
    else:
        data = pd.read_csv(file)
        y = data.PR50M / data.MATHTOT
        X = data.loc[:, "LOWINC":"PCTYRRND"]
        require(X.shape[1] == 12, "unexpected predictors")
    y = y.to_numpy()
    require(np.isfinite(y).all(), "invalid target")
    folds = panels._folds(X, y, task == "regression")
    return X, y, folds


def prepare(X, y, folds, fold):
    """Fit-only standardization, duplicate-protected original fold rotation."""
    r = (folds - fold) % 5
    ids = dict(
        fit=np.flatnonzero(r >= 3),
        discovery=np.flatnonzero(r == 2),
        gate=np.flatnonzero(r == 1),
        test=np.flatnonzero(r == 0),
    )
    a = X.to_numpy(dtype=float)
    keep = np.ptp(a[ids["fit"]], axis=0) > 0
    a = a[:, keep]
    scaler = StandardScaler().fit(a[ids["fit"]])
    safe = dispatch_fit.masked_labels(y, folds, fold)
    parts = {k: (scaler.transform(a[ix]), safe[ix], ix) for k, ix in ids.items()}
    return parts, list(X.columns[keep])


def phase(name, fold, role, yfit, y, ids, z, median, predict):
    scores, meta = dispatch_score.score(
        name, fold, role, TASKS[name][0], yfit, y, ids, z, median, predict
    )
    dispatch_fit.check_tables(scores)
    sizes = [meta["pc"][k]["n"] for k in ("first", "second")]
    require(
        sizes == [meta["random"][k]["n"] for k in ("first", "second")], "cohort size"
    )
    return dict(scores=scores, sizes=sizes)


def train(name, fold, data):
    X, y, folds = data
    parts, labels = prepare(X, y, folds, fold)
    x, yfit, _ = parts["fit"]
    center = x.mean(axis=0)
    design = x - center
    gram = design.T @ design
    groups, _ = fit.clustered(gram, [[i] for i in range(len(labels))])
    z, _ = fit.projections(parts, gram, center)
    cut = float(np.median(z["fit"]))
    family = fit.RidgeFamily(parts, TASKS[name][0], groups, design, center, gram)
    test_ids = parts["test"][2]
    pred = np.empty((256, len(test_ids), len(family.base)))

    def predict(mask):
        out = family(mask)
        pred[mask] = out["test"]
        return np.concatenate([out[k] for k in dispatch_fit.VAL])

    def joined(i):
        return np.concatenate([parts[k][i] for k in dispatch_fit.VAL])

    val = phase(
        name,
        fold,
        "validation",
        yfit,
        joined(1),
        joined(2),
        np.concatenate([z[k] for k in dispatch_fit.VAL]),
        cut,
        predict,
    )
    require(family.done == set(range(256)) and np.isfinite(pred).all(), "invalid fits")
    val.update(
        task=name,
        fold=fold,
        source=TASKS[name][1],
        folds=digest(folds.astype(np.uint8).tobytes()),
        fit_rows=len(yfit),
        groups=[[labels[i] for i in g] for g in groups],
        cut=cut,
        predictions=digest(pred.tobytes()),
    )
    return val, (test_ids, z["test"], pred)


def decide(val):
    choices = {}
    for g, source in val["scores"].items():
        plan = dispatch_study.decide(source)
        # Check the original rules against the independent tie-resolution code.
        winners = review_ties.validate(
            g,
            val["task"],
            val["fold"],
            source["first"],
            source["second"],
            plan["risks"],
            plan["backups"],
        )
        methods = {k: winners["choices"][v] for k, v in METHODS.items()}
        choices[g] = dict(plan=plan, nominees=methods)
    return choices


def lock(directory, validation, create):
    require(digest((BASE / "PLAN.md").read_bytes()) == PLAN, "study plan changed")
    require(
        [(v["task"], v["fold"]) for v in validation]
        == [(n, f) for n in TASKS for f in range(5)],
        "missing panel",
    )
    for v in validation:
        require(
            v["source"] == TASKS[v["task"]][1] and set(v["scores"]) == set(REGIMES),
            "invalid validation source",
        )
        dispatch_fit.check_tables(v["scores"])
    key = frozen(directory / "validation.json", encode(validation), create)
    raw = encode(
        dict(plan=PLAN, validation=key, choices=[decide(v) for v in validation])
    )
    return frozen(directory / "lock.json", raw, create)


def fit_then_score(directory):
    """All test predictions remain in memory. Lock all validation choices first."""
    data = {name: load(name) for name in TASKS}
    validation, pending = [], []
    for name in TASKS:
        for fold in range(5):
            val, cache = train(name, fold, data[name])
            validation.append(val)
            pending.append(cache)
    key = lock(directory, validation, True)
    print("Validation decisions and menus locked", key, flush=True)
    tests = []
    for v, (ids, z, pred) in zip(validation, pending, strict=True):
        name, f = v["task"], v["fold"]
        _, y, folds = data[name]
        require(np.array_equal(ids, np.flatnonzero(folds == f)), "test rows changed")
        require(v["predictions"] == digest(pred.tobytes()), "test predictions changed")
        yfit = y[(folds - f) % 5 >= 3]
        out = phase(name, f, "test", yfit, y[ids], ids, z, v["cut"], pred.__getitem__)
        tests.append(dict(task=name, fold=f, **out))
    require(digest((directory / "lock.json").read_bytes()) == key, "lock changed")
    frozen(directory / "external.json", encode(dict(lock=key, tests=tests)), True)


def compare(nominees, costs):
    values = {k: fmean(costs[i] for i in picks) for k, picks in nominees.items()}
    for a, b in PAIRS:
        values[f"{a}_minus_{b}"] = values[a] - values[b]
    values["outside"] = fmean(
        i not in nominees["initial"] for i in nominees["unrestricted"]
    )
    return values


def evaluate(v, dec, test):
    require((v["task"], v["fold"]) == (test["task"], test["fold"]), "test order")
    dispatch_fit.check_tables(test["scores"])
    for g in REGIMES:
        out = dispatch_study.external(dec[g]["plan"], v["scores"][g], test["scores"][g])
        choices = dec[g]["nominees"]
        for metric, label in METRICS.items():
            costs = out["stability"][label]["costs"]
            check = review_ties.profile(
                {d: r[label] for d, r in out["by_mask"].items()}
            )
            np.testing.assert_allclose(costs, check["p1"], atol=1e-12, rtol=0)
            yield dict(
                regime=g,
                metric=metric,
                task=v["task"],
                fold=v["fold"],
                **compare(choices, costs),
            )


def average(rows, by_task):
    output = []
    for g in REGIMES:
        for metric in METRICS:
            for task in TASKS if by_task else (None,):
                subset = [
                    r
                    for r in rows
                    if r["regime"] == g
                    and r["metric"] == metric
                    and (task is None or task == r["task"])
                ]
                require(len(subset) == (5 if by_task else 4), "wrong denominator")
                result = dict(regime=g, metric=metric)
                if by_task:
                    result.update(task=task)
                for k in subset[0]:
                    if k not in ("regime", "metric", "task", "fold"):
                        result[k] = fmean(r[k] for r in subset)
                output.append(result)
    return output


def table(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def replay(directory, create=False):
    def read(name):
        return json.loads((directory / name).read_bytes())

    val = read("validation.json")
    key = lock(directory, val, False)
    choices = read("lock.json")["choices"]
    external = read("external.json")
    require(key == external["lock"], "unmatched decision lock")
    rows = [
        r
        for trio in zip(val, choices, external["tests"], strict=True)
        for r in evaluate(*trio)
    ]
    tasks = average(rows, True)
    summary = average(tasks, False)
    for stem, data in (("folds", rows), ("tasks", tasks), ("summary", summary)):
        frozen(directory / f"{stem}.csv", table(data), create)
    names = (
        "validation.json",
        "lock.json",
        "external.json",
        "folds.csv",
        "tasks.csv",
        "summary.csv",
    )
    inventory = {name: digest((directory / name).read_bytes()) for name in names}
    frozen(directory / "hashes.json", encode(inventory), create)
    for r in tasks + summary:
        if r["regime"] == "pc" and r["metric"] == "L":
            print(
                r.get("task", "equal mean"),
                "unrestricted minus restricted",
                f"{r['unrestricted_minus_restricted']:+.10f}",
            )
    print("Verified 20 rotations, 40 panels and 80 evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit"))
    parser.add_argument("--out", type=Path, default=BASE / "tasks")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.mode == "run":
            args.out.mkdir(parents=True, exist_ok=True)
            fit_then_score(args.out)
        replay(args.out, args.mode == "run")
