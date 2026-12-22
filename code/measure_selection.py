"""Time a fresh fit/discovery decision for each method and eight-group panel.

From Icomp use ../venv/Scripts/python.exe -B code/measure_selection.py
"""

# ruff: noqa: E402
import os

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns, process_time_ns

from threadpoolctl import threadpool_info, threadpool_limits
from bench_data import DATASETS, load_data, task_of
from run_index import panel
from time_six import METHODS, OUT, select
from utility import Utility

WORKERS = 4
FILTERS = ("f_score", "mi", "ridge_coef", "extra_trees")


class Discovery:
    """Expose a full domain, with lazy discovery values cached only by Utility."""

    def __init__(self, model):
        self.model = model

    def __contains__(self, m):
        return 0 <= m < 256

    def __getitem__(self, m):
        return self.model.score("discovery", m)

    def items(self):
        for m in range(256):
            yield m, self[m]


def measure(method, parts, groups, task):
    cpu = process_time_ns()
    start = perf_counter_ns()
    if method == "random":
        model = None
        result = select({}, method)
    else:
        model = Utility(parts, groups, task, "ridge")
        result = select(Discovery(model), method)
    ms = (perf_counter_ns() - start) / 1e6
    cpu_ms = (process_time_ns() - cpu) / 1e6
    masks = (
        [] if model is None else [m for role, m in model.cache if role == "discovery"]
    )
    if model is not None and len(masks) != len(model.cache):
        raise RuntimeError("Unexpected utility role")
    return dict(
        method=method,
        elapsed_ms=ms,
        cpu_ms=cpu_ms,
        masks=len(masks),
        solves=len(masks) - int(0 in masks),
        selected=json.dumps(result),
    )


def worker(name):
    data = load_data(name)
    task = task_of(name)
    rows = []
    with threadpool_limits(limits=1):
        blas = {
            lib["prefix"]: lib["num_threads"]
            for lib in threadpool_info()
            if lib["user_api"] == "blas"
        }
        if not blas or set(blas.values()) != {1}:
            raise RuntimeError(f"Expected single-thread BLAS, got {blas}")
        for fold in range(5):
            split, groups, labels = panel(name, data, fold)
            parts = {k: split[k] for k in ("fit", "discovery")}
            seed = 731000 + 1000 * DATASETS.index(name) + fold
            for position, method in enumerate(
                Random(seed).sample(METHODS, len(METHODS))
            ):
                timing = measure(method, parts, groups, task)
                rows.append(
                    dict(
                        dataset=name,
                        fold=fold,
                        position=position,
                        seed=seed,
                        labels=labels,
                        **timing,
                    )
                )
            print(name, fold, "complete", flush=True)
    return rows, blas


def summary(method, values):
    qs = quantiles(values, n=100, method="inclusive")
    return dict(
        method=method,
        panels=len(values),
        median_ms=median(values),
        q25_ms=qs[24],
        q75_ms=qs[74],
        p95_ms=qs[94],
        min_ms=min(values),
        max_ms=max(values),
    )


def save(name, rows):
    with (OUT / f"end_to_end{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with (OUT / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(rows):
    # No persisted decision or budget is loaded until all timers have stopped.
    source = (OUT / "choices.json").read_bytes()
    expected = {(d["dataset"], d["fold"]): d for d in json.loads(source)}
    reference = {
        (d["dataset"], int(d["fold"]), d["method"]): (
            int(d["logical_masks"]),
            int(d["nonempty_masks"]),
        )
        for d in read_csv("selector_cost.csv")
    }
    if len(rows) != 850 or {
        (r["dataset"], r["fold"], r["method"]) for r in rows
    } != set(reference):
        raise ArithmeticError("Missing or repeated measurements")
    for row in rows:
        key = row["dataset"], row["fold"]
        choice = expected[key]
        m = row["method"]
        if choice["labels"] != row.pop("labels") or sorted(
            choice["selected"][m]
        ) != sorted(json.loads(row["selected"])):
            raise AssertionError((key, m, "selection mismatch"))
        if reference[*key, m] != (row["masks"], row["solves"]):
            raise AssertionError((key, m, "score budget mismatch"))
    return hashlib.sha256(source).hexdigest()


def describe(title, results):
    lines = [
        f"## {title}",
        "",
        "| 方法 | 中位数 ms | 四分位区间 ms | P95 ms |",
        "|---|---:|---:|---:|",
    ]
    for s in results:
        lines.append(
            f"| {s['method']} | {s['median_ms']:.4f} | {s['q25_ms']:.4f}–{s['q75_ms']:.4f} | {s['p95_ms']:.4f} |"
        )
    return lines


def main():
    start = perf_counter_ns()
    first = ["credit_card_fraud", "isolet", "gisette", "digits"]
    tasks = first + [n for n in DATASETS if n not in first]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        records = list(pool.map(worker, tasks))
    seconds = (perf_counter_ns() - start) / 1e9
    rows = [r for batch, _ in records for r in batch]
    digest = verify(rows)
    main_stats = [
        summary(m, [r["elapsed_ms"] for r in rows if r["method"] == m]) for m in METHODS
    ]
    per_task = [
        dict(
            dataset=d,
            **summary(
                m,
                [
                    r["elapsed_ms"]
                    for r in rows
                    if r["method"] == m and r["dataset"] == d
                ],
            ),
        )
        for d in DATASETS
        for m in METHODS
    ]
    old = read_csv("rank_times.csv")
    if len(old) != 50 or {(r["dataset"], int(r["fold"])) for r in old} != {
        (d, f) for d in DATASETS for f in range(5)
    }:
        raise ValueError("Unexpected filter coverage")
    filters = [summary(m, [float(r[m + "_ms"]) for r in old]) for m in FILTERS]
    save("", rows)
    save("_summary", main_stats)
    save("_task", per_task)
    save("_filter_stage", filters)
    report = dict(
        scope="One independent selection per prepared fit/discovery panel per method. Includes fresh ridge sufficient statistics, lazy subset solves, prediction, discovery utility, and choice. Random returns all pairs without fitting.",
        exclusions="No data loading, splitting, preprocessing, evaluation of selected models or test scoring in the timer. No existing discovery scores read.",
        filters="Separate archived fit-only scoring stages in rank_times.csv, without shared encoding or final ranking, no reruns.",
        protocol="Sequential shuffled methods within dataset and fold. Up to four parallel dataset processes. One BLAS thread per worker. Wall-clock milliseconds under concurrent load, one observation per fold. Five rotations per dataset.",
        python=platform.python_version(),
        processor=platform.processor(),
        workers=WORKERS,
        blas_threads={d: b for d, (_, b) in zip(tasks, records)},
        controls_verified=len(rows),
        choices_sha256=digest,
        full_run_seconds=seconds,
        methods=main_stats,
        prior_filter_stages=filters,
    )
    (OUT / "end_to_end.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# 八选六的实际选择耗时",
        "",
        "从预处理好的八组数据开始，到输出删除组对为止。每个方法每折从零构造独立的岭回归统计量，按需解方程、预测并计算发现集效用。重复查询命中本方法的缓存。随机对照直接返回全部 28 对。未读取已有的效用表。计时排除数据加载、划分、预处理、最终模型评价和测试打分。",
        "",
        "共十个数据集，每个数据集五折。最多四个数据集并行，每个进程使用单线程 BLAS。每折打乱 17 个方法的执行顺序，每种方法测一次。表中为 50 折实际经过时间的分布，受并发负载和数据集规模影响。850 项选择与 choices.json 一致，读取的不同子集数和非空方程数均与 selector_cost.csv 一致。",
        "",
        *describe("主实验的独立选择计时", main_stats),
        "",
        *describe("既有过滤法的特征评分阶段", filters),
        "",
        "过滤法各项沿用 rank_times.csv 的单独评分阶段，不含共享编码和最终排序。此处单列，不与主实验计算加速比。",
        "",
        "逐折计时见 end_to_end.csv，各数据集的中位数见 end_to_end_task.csv。在 Icomp 内运行 `..\\venv\\Scripts\\python.exe -B code\\measure_selection.py` 可重新测量。",
    ]
    (OUT / "end_to_end.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(rows), "verified in", seconds, "seconds")
    for row in main_stats:
        print(row["method"], row["median_ms"])


if __name__ == "__main__":
    main()
