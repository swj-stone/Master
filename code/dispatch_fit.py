"""Two-stage ridge scoring. Run dispatch_fit.py fit, then dispatch_fit.py test after lock."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

# This import limits BLAS threads before importing numpy.
from cohort_fit import (
    DATASETS,
    RidgeFamily,
    clustered,
    load_data,
    prepare,
    projections,
    task_of,
    write,
)
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis" / "dispatch"
CACHE = ROOT / "tmp" / "dispatch" / "predictions"
GROUPS = ROOT / "analysis" / "cohorts" / "meta"
ALL = {f"{d}-{f}.json" for d in DATASETS for f in range(5)}
VAL = ("discovery", "gate")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def masked_labels(y, folds, fold):
    """Test outcomes are hidden for the entire fit stage."""
    safe = np.zeros_like(y)
    visible = folds != fold
    safe[visible] = y[visible]
    return safe


def check_tables(tables):
    if set(tables) != {"pc", "random"}:
        raise ValueError("missing cohort regime")
    for pair in tables.values():
        if set(pair) != {"first", "second"}:
            raise ValueError("missing score table")
        for row in pair.values():
            values = np.asarray(row)
            if values.shape != (256,) or not np.all(
                (values >= -1e-12) & (values <= 1 + 1e-12)
            ):
                raise ValueError("invalid utility")


def fit(name, fold, data, plan_hash):
    from dispatch_score import score

    filename = f"{name}-{fold}.json"
    prior = json.loads((GROUPS / filename).read_bytes())
    features, all_y, folds = data
    fold_hash = sha256(folds.astype("uint8").tobytes()).hexdigest()
    if fold_hash != prior["folds_sha256"]:
        raise ValueError("unexpected fold assignment")
    task = task_of(name)
    started = perf_counter()
    y = masked_labels(all_y, folds, fold)
    parts, units, labels = prepare(name, features, y, folds, fold, features.shape[1])
    xt, _, ids = parts["test"]
    # RidgeFamily sizes constant predictions from the response vector's length.
    # Keep an uninformative placeholder of that length, with no test outcomes.
    parts["test"] = (xt, np.zeros(len(ids)), ids)
    if not np.array_equal(ids, np.flatnonzero(folds == fold)):
        raise ValueError("unexpected test row order")
    x, yfit, _ = parts["fit"]
    center = x.mean(axis=0)
    design = x - center
    gram = design.T @ design
    nodes, _ = clustered(gram, units)
    groups = [[c for i in g for c in units[i]] for g in nodes]
    raw_names = [[labels[i] for i in node] for node in nodes]
    if (
        prior["groups"] != raw_names
        or prior["columns"] != groups
        or prior["labels"] != labels
    ):
        raise ValueError("inconsistent grouping")
    z, pc = projections(parts, gram, center)
    median = float(np.median(z["fit"]))
    if (
        not np.allclose(pc["loading"], prior["pca"]["loading"], atol=1e-12, rtol=0)
        or abs(median - prior["score_metadata"]["fit_median"]) > 1e-10
    ):
        raise ValueError("inconsistent PCA")
    prepared = perf_counter()
    ridge = RidgeFamily(parts, task, groups, design, center, gram)
    path = CACHE / f"{name}-{fold}.npz"
    pred = np.empty((256, len(ids), len(ridge.base)), dtype=np.float64)

    def predict(mask):
        result = ridge(mask)
        pred[mask] = result["test"]
        return np.concatenate([result[k] for k in VAL])

    val_y = np.concatenate([parts[k][1] for k in VAL])
    val_ids = np.concatenate([parts[k][2] for k in VAL])
    val_z = np.concatenate([z[k] for k in VAL])
    if np.intersect1d(ids, val_ids).size:
        raise ValueError("validation/test overlap")
    tables, meta = score(
        name, fold, "validation", task, yfit, val_y, val_ids, val_z, median, predict
    )
    scored = perf_counter()
    check_tables(tables)
    if ridge.done != set(range(256)) or not np.isfinite(pred).all():
        raise ArithmeticError("incomplete test predictions")
    scratch = path.with_suffix(".partial")
    with scratch.open("wb") as stream:
        np.savez(stream, predictions=pred, ids=ids, z=z["test"])
    scratch.replace(path)
    cache_hash = digest(path)
    completed = perf_counter()
    common = dict(dataset=name, fold=fold)
    vhash = write(BASE / "validation" / filename, dict(**common, regimes=tables))
    times = dict(
        preparation_s=prepared - started,
        fitting_and_scoring_s=scored - prepared - ridge.times["reference_s"],
        cache_s=completed - scored,
        total_s=completed - started,
        **ridge.times,
    )
    write(
        BASE / "meta" / filename,
        dict(
            **common,
            task=task,
            plan_sha256=plan_hash,
            groups=raw_names,
            cohort_meta_sha256=digest(GROUPS / filename),
            folds_sha256=fold_hash,
            validation_sha256=vhash,
            predictions_sha256=cache_hash,
            fit_median=median,
            n_fit=len(yfit),
            n_test=len(ids),
            ridge=ridge.counts,
            checks=ridge.checks,
            score_metadata=meta,
            timing=times,
        ),
    )
    print("fit", name, fold, round(completed - started, 2), "s", flush=True)


def require_lock(base=BASE):
    raw = (base / "lock.json").read_bytes()
    lock = json.loads(raw)
    decisions = lock.get("hashes", lock.get("decisions", lock))
    if not isinstance(decisions, dict) or not ALL.issubset(decisions):
        raise ValueError("lock must include all 50 decision files")
    plan_hash = digest(base / "PLAN.md")
    for file in sorted(ALL):
        frozen = (base / "decisions" / file).read_bytes()
        if sha256(frozen).hexdigest() != decisions[file]:
            raise ValueError(f"decision changed: {file}")
        choice = json.loads(frozen)
        meta = json.loads((base / "meta" / file).read_bytes())
        if (
            digest(base / "validation" / file) != meta["validation_sha256"]
            or choice["validation"] != meta["validation_sha256"]
            or choice["plan"] != plan_hash
            or meta["plan_sha256"] != plan_hash
            or (choice["dataset"], choice["fold"]) != (meta["dataset"], meta["fold"])
        ):
            raise ValueError(f"validation or plan changed: {file}")
    return sha256(raw).hexdigest()


def external(name, fold, data, lock_hash):
    from dispatch_score import score

    if digest(BASE / "lock.json") != lock_hash:
        raise ValueError("validation lock changed")
    file = f"{name}-{fold}.json"
    meta = json.loads((BASE / "meta" / file).read_bytes())
    path = CACHE / f"{name}-{fold}.npz"
    _, y, folds = data
    if (
        sha256(folds.astype("uint8").tobytes()).hexdigest() != meta["folds_sha256"]
        or digest(path) != meta["predictions_sha256"]
    ):
        raise ValueError("fold assignment or predictions changed")
    yfit = y[(folds - fold) % 5 >= 3]
    with np.load(path, allow_pickle=False) as obj:
        ids, z, pred = obj["ids"], obj["z"], obj["predictions"]
    if (
        not np.array_equal(ids, np.flatnonzero(folds == fold))
        or len(yfit) != meta["n_fit"]
    ):
        raise ValueError("row mismatch")
    start = perf_counter()
    tables, summary = score(
        name,
        fold,
        "test",
        task_of(name),
        yfit,
        y[ids],
        ids,
        z,
        meta["fit_median"],
        pred.__getitem__,
    )
    elapsed = perf_counter() - start
    check_tables(tables)
    common = dict(dataset=name, fold=fold)
    test_hash = write(BASE / "external" / file, dict(**common, regimes=tables))
    write(
        BASE / "test_meta" / file,
        dict(
            **common,
            lock_sha256=lock_hash,
            predictions_sha256=meta["predictions_sha256"],
            external_sha256=test_hash,
            score_metadata=summary,
            scoring_s=elapsed,
        ),
    )
    print("test", name, fold, round(elapsed, 3), "s", flush=True)


def worker(args):
    name, folds, stage, key = args
    with threadpool_limits(limits=1):
        data = load_data(name)
        for f in folds:
            if stage == "fit":
                fit(name, f, data, key)
            else:
                external(name, f, data, key)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument(
        "--folds", nargs="+", choices=range(5), type=int, default=list(range(5))
    )
    args = parser.parse_args()
    if args.stage == "fit":
        if (BASE / "lock.json").exists():
            raise ValueError("a validation lock exists; preserve its inputs")
        key = digest(BASE / "PLAN.md")
        print("PLAN SHA256", key, flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        folders = ["validation", "meta"]
    else:
        key = require_lock()
        folders = ["external", "test_meta"]
    for folder in folders:
        (BASE / folder).mkdir(exist_ok=True)
    priority = ["gisette", "isolet", "credit_card_fraud", "madelon"]
    order = priority + [n for n in DATASETS if n not in priority]
    jobs = [
        (n, list(dict.fromkeys(args.folds)), args.stage, key)
        for n in order
        if n in args.datasets
    ]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker, job) for job in jobs]):
            print(future.result(), "complete", flush=True)
    if args.stage == "test" and key != require_lock():
        raise ValueError("lock changed during evaluation")
    print("Elapsed s", perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
