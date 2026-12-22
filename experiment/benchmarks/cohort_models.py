"""Fit eight groups on all varying predictors. Run from Icomp using the shared venv."""

# ruff: noqa: E402
import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg.lapack import dposv
from scipy.sparse.linalg import eigsh
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_info, threadpool_limits

from experiment.benchmarks.cohort_scores import score
from experiment.benchmarks.datasets import DATASETS, load_data, prepare, task_of
from experiment.paths import RESULT_DIR

BASE = RESULT_DIR / "cohorts"
ROLES = ("discovery", "gate", "test")


def clustered(gram, units):
    """Stable median bisections. Restore raw order before each subdivision."""
    n = len(units)
    if n < 8:
        raise ValueError("at least eight groups required")
    if n == 8:
        return [[i] for i in range(n)], []
    if any(len(g) != 1 for g in units):
        raise ValueError("unexpected expanded columns")
    norm = np.sqrt(gram.diagonal())
    ids = np.asarray([g[0] for g in units])
    nodes = [np.arange(n)]
    anchors = []
    for _ in range(3):
        children = []
        for node in nodes:
            cols = ids[node]
            a = cols[0]
            ca = np.abs(gram[a, cols]) / (norm[a] * norm[cols])
            j = 1 + int(np.argmin(ca[1:]))
            b = cols[j]
            cb = np.abs(gram[b, cols]) / (norm[b] * norm[cols])
            order = node[np.argsort(cb - ca, kind="stable")]
            half = (len(order) + 1) // 2
            children.extend((np.sort(order[:half]), np.sort(order[half:])))
            anchors.append((int(node[0]), int(node[j])))
        nodes = children
    return [node.tolist() for node in nodes], anchors


def projections(parts, gram, center):
    v0 = np.random.default_rng(731).standard_normal(len(center))
    vals, vecs = eigsh(gram, k=2, which="LA", v0=v0, tol=1e-12)
    v = vecs[:, -1]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    residual = float(np.linalg.norm(gram @ v - vals[-1] * v) / vals[-1])
    if not residual < 1e-9:
        raise ArithmeticError("PCA residual")
    z = {k: x @ v - center @ v for k, (x, _, _) in parts.items()}
    return z, dict(
        loading=v.tolist(),
        gram_top_two=vals[::-1].tolist(),
        relative_residual=residual,
        explained_fraction=float(vals[-1] / gram.trace()),
    )


def solve_spd(matrix, rhs):
    _, solution, status = dposv(matrix, rhs, lower=1, overwrite_a=1, overwrite_b=0)
    if status:
        raise ArithmeticError(f"Cholesky error {status}")
    return solution


class RidgeFamily:
    """One solve per nonempty mask. Share fitted coefficients across all roles."""

    def __init__(self, parts, task, groups, design, center, gram):
        self.parts, self.groups, self.design, self.center = (
            parts,
            groups,
            design,
            center,
        )
        y = parts["fit"][1]
        if task == "regression":
            self.target = y[:, None].astype(float)
        else:
            labels = np.unique(y)
            if task == "binary":
                labels = labels[1:]
            self.target = (y[:, None] == labels).astype(float)
        self.base = self.target.mean(axis=0)
        self.Y = self.target - self.base
        self.cross = design.T @ self.Y
        self.gram = gram
        self.gram.flat[:: gram.shape[0] + 1] += 1
        self.kernels = []
        if design.shape[1] > len(design):
            for group in groups:
                block = design[:, group]
                self.kernels.append(block @ block.T)
        self.times = dict(primal_s=0.0, dual_s=0.0, prediction_s=0.0, reference_s=0.0)
        self.counts = dict(primal=0, dual=0)
        self.checks = []
        self.done = set()

    def check(self, mask, cols, result, kind):
        """Compare predictions with an independent sklearn refit."""
        t = perf_counter()
        x = self.parts["fit"][0][:, cols]
        ref = Ridge(alpha=1.0, fit_intercept=True, solver="cholesky").fit(
            x, self.target
        )
        errors = []
        for key in ROLES:
            z = self.parts[key][0][:, cols]
            direct = ref.predict(z).reshape(result[key].shape)
            errors.append(float(np.max(np.abs(direct - result[key]))))
        err = max(errors)
        if not err < 1e-7:
            raise ArithmeticError((mask, kind, err))
        self.checks.append(
            dict(mask=mask, columns=len(cols), kind=kind, max_abs_error=err)
        )
        self.times["reference_s"] += perf_counter() - t

    def __call__(self, mask):
        if mask in self.done or mask not in range(256):
            raise ValueError("invalid mask")
        self.done.add(mask)
        if not mask:
            return {
                k: np.broadcast_to(self.base, (len(self.parts[k][1]), len(self.base)))
                for k in ROLES
            }
        t = perf_counter()
        used = [i for i in range(8) if mask & (1 << i)]
        cols = [c for i in used for c in self.groups[i]]
        if len(cols) <= len(self.design):
            kind = "primal"
            beta = solve_spd(self.gram[np.ix_(cols, cols)].T, self.cross[cols])
        else:
            kind = "dual"
            kernel = self.kernels[used[0]].copy()
            for i in used[1:]:
                kernel += self.kernels[i]
            kernel.flat[:: len(kernel) + 1] += 1
            alpha = solve_spd(kernel.T, self.Y)
            beta = (self.design.T @ alpha)[cols]
        self.counts[kind] += 1
        self.times[kind + "_s"] += perf_counter() - t
        t = perf_counter()
        coef = np.zeros_like(self.cross)
        coef[cols] = beta
        intercept = self.base - self.center @ coef
        result = {k: self.parts[k][0] @ coef + intercept for k in ROLES}
        self.times["prediction_s"] += perf_counter() - t
        if mask in (1, 255) or (kind == "dual" and self.counts["dual"] == 1):
            self.check(mask, cols, result, kind)
        return result


def write(path, obj):
    raw = (json.dumps(obj, allow_nan=False, ensure_ascii=False) + "\n").encode()
    stage = path.with_suffix(".partial")
    stage.write_bytes(raw)
    stage.replace(path)
    return sha256(raw).hexdigest()


def run_fold(name, data, fold, load_s, output):
    start = perf_counter()
    task = task_of(name)
    p = data[0].shape[1]
    parts, units, labels = prepare(name, *data, fold, p)
    t1 = perf_counter()
    x = parts["fit"][0]
    center = x.mean(axis=0)
    design = x - center
    gram = design.T @ design
    nodes, anchors = clustered(gram, units)
    groups = [[c for i in g for c in units[i]] for g in nodes]
    if sorted(sum(nodes, [])) != list(range(len(units))) or sorted(
        sum(groups, [])
    ) != list(range(x.shape[1])):
        raise ValueError("non-partition of predictors")
    raw_names = [[labels[i] for i in node] for node in nodes]
    z, pc = projections(parts, gram, center)
    t2 = perf_counter()
    ridge = RidgeFamily(parts, task, groups, design, center, gram)
    t3 = perf_counter()
    validation, external, metadata = score(parts, z, task, ridge)
    end = perf_counter()
    if len(ridge.done) != 256 or sum(ridge.counts.values()) != 255:
        raise ArithmeticError("incomplete model table")
    for tables in (validation, external):
        if set(tables) != {"hard", "soft", "iid"} or any(
            set(views) != {"first", "second"}
            or any(len(a) != 256 for a in views.values())
            for views in tables.values()
        ):
            raise ValueError("incomplete cohort output")
    if external["iid"]["first"] != external["iid"]["second"]:
        raise ValueError("homogeneous test tables differ")
    file = f"{name}-{fold}.json"
    header = dict(dataset=name, fold=fold)
    hashes = {
        k: write(output / k / file, dict(**header, regimes=tables))
        for k, tables in (("validation", validation), ("external", external))
    }
    times = dict(
        load_dataset_once_s=load_s,
        prepare_s=t1 - start,
        gram_groups_pca_s=t2 - t1,
        ridge_setup_s=t3 - t2,
        **ridge.times,
        cohort_scoring_s=end - t3 - sum(ridge.times.values()),
        total_s=end - start,
        without_reference_s=end - start - ridge.times["reference_s"],
    )
    plan = output / "PLAN.md"
    meta = dict(
        **header,
        task=task,
        groups=raw_names,
        columns=groups,
        labels=labels,
        anchors=[[labels[i], labels[j]] for i, j in anchors],
        raw_features=p,
        varying_features=len(units),
        expanded_features=x.shape[1],
        counts={k: len(a) for k, (a, _, _) in parts.items()},
        fit_rows=len(x),
        pca=pc,
        score_metadata=metadata,
        ridge=ridge.counts,
        checks=ridge.checks,
        timing=times,
        folds_sha256=sha256(data[2].astype("uint8").tobytes()).hexdigest(),
        plan_sha256=sha256(plan.read_bytes()).hexdigest() if plan.is_file() else None,
        table_sha256=hashes,
    )
    write(output / "meta" / file, meta)
    print(
        name,
        fold,
        "done",
        len(units),
        "predictors",
        ridge.counts,
        round(end - start, 2),
        "s",
        flush=True,
    )


def worker(job):
    name, folds, output = job
    with threadpool_limits(limits=1):
        if any(
            info["num_threads"] != 1
            for info in threadpool_info()
            if info["user_api"] == "blas"
        ):
            raise RuntimeError("BLAS thread limit")
        print("starting", name, flush=True)
        t = perf_counter()
        data = load_data(name)
        load_s = perf_counter() - t
        for fold in folds:
            run_fold(name, data, fold, load_s, output)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument(
        "--folds", nargs="+", type=int, choices=range(5), default=list(range(5))
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=BASE)
    args = p.parse_args()
    for sub in ("validation", "external", "meta"):
        (args.output / sub).mkdir(exist_ok=True, parents=True)
    priority = ["gisette", "isolet", "credit_card_fraud", "madelon"]
    jobs = [
        (name, args.folds, args.output)
        for name in priority + [d for d in DATASETS if d not in priority]
        if name in args.datasets
    ]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print("Completed", *pool.map(worker, jobs), flush=True)
    print("Elapsed", round(perf_counter() - start, 2), "s")


if __name__ == "__main__":
    main()
