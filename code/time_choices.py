"""Measure real paired validation tables and four standalone choices.

From Icomp run ../venv/Scripts/python.exe -B code/time_choices.py.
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
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from box_regret import EPS, solve
from run_index import DATASETS, N, Utility, load_data, panel, task_of
from segment import _layout, solve_segment

BASE = Path(__file__).resolve().parents[1] / "analysis" / "regret"
BATCHES = 5
REPS = {"center": 64, "endpoints": 32, "segment": 2, "box": 1}


def direct(tables):
    """Maximize each budget envelope, then minimize max regret over the rows."""
    actions, masks, starts, weights = _layout(N, 2)
    layers = np.maximum.reduceat(tables[:, masks], starts, axis=2)
    area = (np.maximum.accumulate(layers, axis=2) * weights).sum(axis=2)
    regret = (area.max(axis=1, keepdims=True) - area).max(axis=0)
    return [actions[i] for i in np.flatnonzero(regret <= regret.min() + EPS)]


def decide(tables, method):
    if method == "center":
        return direct((tables[:1] + tables[1:]) * 0.5)
    if method == "endpoints":
        return direct(tables)
    if method == "segment":
        return solve_segment(tables[0], tables[1], N, 2)
    if method == "box":
        a, b = tables.tolist()
        box = {s: (x, y) if x <= y else (y, x) for s, (x, y) in enumerate(zip(a, b))}
        return solve(box, N, 2, engine="linear")
    raise ValueError(method)


def verify(out, method, plan):
    key = {
        "box": "coupled",
        "segment": "segment",
        "center": "joint",
        "endpoints": "two_views",
    }[method]
    if method in ("box", "segment"):
        expected = plan if method == "box" else plan["segment"]
        if method == "box" and (out["calls"] != plan["calls"] or out["total"] != 756):
            raise ArithmeticError("Unexpected pruning counts")
        if (
            max(abs(v - expected["risks"][str(d)]) for d, v in out["risks"].items())
            > EPS
        ):
            raise ArithmeticError(f"{method} regret changed")
        out = out["selected"]
    if sorted(out) != sorted(plan["chosen"][key]):
        raise ArithmeticError(f"{method} choice changed")


def time_choices(rec, plan, rng):
    tables = np.clip(np.array([rec["first"], rec["second"]]), 0.0, 1.0)
    samples = {k: [] for k in REPS}
    for method in REPS:
        verify(decide(tables, method), method, plan)
    for _ in range(BATCHES):
        for method in rng.sample(list(REPS), len(REPS)):
            count = REPS[method]
            start = perf_counter_ns()
            for _ in range(count):
                decision = decide(tables, method)
            elapsed = perf_counter_ns() - start
            verify(decision, method, plan)
            samples[method].append(elapsed / (1e6 * count))
    return {f"{k}_ms": median(v) for k, v in samples.items()}


def rebuild(rec, data):
    name, f = rec["dataset"], rec["fold"]
    parts, groups, labels = panel(name, data, f)
    digest = hashlib.sha256(data[2].astype("uint8").tobytes()).hexdigest()
    if rec["folds_sha256"] != digest or rec["labels"] != labels or len(groups) != N:
        raise ValueError(f"Panel mismatch {name} {f}")
    inputs = {k: parts[k] for k in ("fit", "discovery", "gate")}
    task = task_of(name)
    start = perf_counter_ns()
    model = Utility(inputs, groups, task, "ridge")
    first = [model.score("discovery", s) for s in range(1 << N)]
    mid = perf_counter_ns()
    second = [model.score("gate", s) for s in range(1 << N)]
    end = perf_counter_ns()
    error = float(
        np.max(
            np.abs(np.array([first, second]) - np.array([rec["first"], rec["second"]]))
        )
    )
    if not error <= EPS or len(model.cache) != 512:
        raise ArithmeticError((name, f, error))
    return dict(
        first_ms=(mid - start) / 1e6,
        second_ms=(end - mid) / 1e6,
        table_ms=(end - start) / 1e6,
        max_score_error=error,
    )


def describe(rows):
    lines = [
        "# 实际验证表上的八选六计时",
        "",
        "仅使用十个真实任务的 50 对验证分数表。每张表有 256 项。每对表比较所有 28 个删除两组的方案。计时从两张已截断至 [0,1] 的 NumPy 数组开始，包含每种方法特有的转换和决策计算。读取文件、共同的截断、训练及外部检验不在选择计时内。",
        "",
        "中心法先逐模型平均两表，再最大化可达超体积。双端点法在两个实测场景分别求最优前沿，再最小化两者的最大遗憾。二者直接向量化计算。线段法对两表使用同一个插值系数。区间盒法允许每个模型各自取其区间内的分数，在所有方案之间共享该值，采用线性差值算法和剪枝。所有方法保留 1e-12 范围内的全部并列解。",
        "",
        "每折每法先预热一次，再进行五批，各批打乱方法顺序。中心、双端点、线段及区间盒每批分别调用 64、32、2、1 次，报告每批平均耗时的中位数。中心、双端点和线段复用仅依赖维度的掩码布局。区间盒计时包括生成区间字典、构造分层和剪枝。原有求解器同时计算的证据或辅助结果也在计时内。不同方法优化的目标和实现方式不同。",
        "",
        "另从预处理好的面板重新计算一次两张原始验证表。第一表包含构造岭回归统计量以及发现集的预测和打分。第二表复用同一组统计量，在独立复核集上再次求解和评分。每张表都为 255 个非空子集解小型方程，空集取常量。计时不含原始文件读取、划分、筛选和标准化。两个阶段分开测量，未使用测试分数。",
        "",
        "| 阶段 | 中位数 ms | 四分位区间 ms | P95 ms |",
        "|---|---:|---:|---:|",
    ]
    stages = {
        "center": "中心",
        "endpoints": "双端点",
        "segment": "线段",
        "box": "区间盒",
        "first": "重算第一张表",
        "second": "重算第二张表",
        "table": "重算两张表合计",
    }
    for key, label in stages.items():
        vals = [r[key + "_ms"] for r in rows]
        qs = quantiles(vals, n=100, method="inclusive")
        lines.append(
            f"| {label} | {median(vals):.4f} | {qs[24]:.4f}–{qs[74]:.4f} | {qs[94]:.4f} |"
        )
    calls = [r["box_calls"] for r in rows]
    lines.extend(
        [
            "",
            f"剪枝前每折有 756 个有序对。50 折合计 37,800 个有序对，剪枝后仅有 {sum(bool(c) for c in calls)} 折需要调用线性差值函数，共 {sum(calls)} 次。每折调用次数中位数为 {median(calls):g}，范围 {min(calls)}–{max(calls)}。单次差值计算的加速不能直接外推到选择或模型评分的总耗时。以上 50 折来自同一批任务的重复划分，时间分布也反映任务规模差异。",
            "",
            f"200 个决策集合与验证记录完全相同。两种求解器的逐方案风险误差不超过 1e-12。重算 25,600 个分数的最大绝对误差为 {max(r['max_score_error'] for r in rows):.3g}。",
            "",
            f"使用 Python {platform.python_version()}，NumPy {np.__version__}，{platform.processor()}。单进程，单线程 BLAS，顺序随机种子 731。机器负载会影响时间。在 Icomp 内运行 `..\\venv\\Scripts\\python.exe -B code\\time_choices.py` 可复测。",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    rng = Random(731)
    rows = []
    expected = {f"{d}-{f}.json" for d in DATASETS for f in range(5)}
    if {p.name for p in (BASE / "real").glob("*.json")} != expected:
        raise ValueError("Missing or unexpected real validation tables")
    with threadpool_limits(limits=1):
        if any(
            lib["num_threads"] != 1
            for lib in threadpool_info()
            if lib["user_api"] == "blas"
        ):
            raise RuntimeError("Expected single-threaded BLAS")
        for name in DATASETS:
            data = load_data(name)
            for fold in range(5):
                filename = f"{name}-{fold}.json"
                raw = (BASE / "real" / filename).read_bytes()
                rec = json.loads(raw)
                plan = json.loads((BASE / "segment_plans" / filename).read_bytes())
                digest = hashlib.sha256(raw).hexdigest()
                if (rec["dataset"], rec["fold"], rec["n"]) != (name, fold, N) or plan[
                    "validation_sha256"
                ] != digest:
                    raise ValueError(f"Mismatched validation table {filename}")
                rows.append(
                    dict(
                        dataset=name,
                        fold=fold,
                        **time_choices(rec, plan, rng),
                        **rebuild(rec, data),
                        box_calls=plan["calls"],
                        validation_sha256=digest,
                    )
                )
            print(name, "complete", flush=True)
    with (BASE / "choice_time.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (BASE / "choice_time.md").write_text(describe(rows), encoding="utf-8")
    print({key: median(r[key] for r in rows) for key in rows[0] if key.endswith("_ms")})


if __name__ == "__main__":
    main()
