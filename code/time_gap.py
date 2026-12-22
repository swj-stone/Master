"""Time two signed-gap kernels on the same synthetic envelope layers.

From Icomp, use ../venv/Scripts/python.exe -B code/time_gap.py.
"""

import csv
import gc
import hashlib
import platform
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

from box_regret import _dp
from linear_gap import gap


OUT = Path(__file__).resolve().parents[1] / "analysis" / "regret"
SCALE = 1 << 20
SIZES = tuple(2**j for j in range(3, 11))
CASES = 21
SEED = 731


def instance(n, trial):
    """Dense, realizable layers for two disjoint two-group deletions.

    Each side has exclusive masks through size n-2. Shared masks can occur
    through size n-4. A shared model may take any value from zero to h[j].
    All positive scores differ, so the DP grid has exactly 3n-7 entries.
    """
    rng = Random(SEED * 10**7 + n * 1000 + trial)
    v = rng.sample(range(1, SCALE), 3 * n - 8)
    m = n - 2
    a = [0, *sorted(v[:m])]
    b = [0, *sorted(v[m : 2 * m])]
    a.extend([a[-1]] * 2)
    b.extend([b[-1]] * 2)
    h = [0, *v[2 * m :], 0, 0, 0, 0]
    weights = [10] * n + [n]
    if len({*a, *b, *h}) != 3 * n - 7 or len(h) != n + 1:
        raise ArithmeticError("unexpected layer count")
    integers = (a, b, h, weights)
    raw = tuple([x / SCALE for x in row] for row in (a, b, h))
    return integers, (*raw, [1 / n] * n + [0.1])


def timed(fn, args, repeats):
    start = perf_counter_ns()
    for _ in range(repeats):
        answer = fn(*args)
    elapsed_us = (perf_counter_ns() - start) / (1000 * repeats)
    return answer, elapsed_us


def run_size(n):
    # For fast calls, batch many invocations to reduce timer overhead.
    reps = {"linear": max(1, 2048 // n), "dp": max(1, 4096 // (n * n))}
    kernels = {"linear": gap, "dp": _dp}
    _, warmup = instance(n, CASES)
    for fn in kernels.values():
        fn(*warmup)
    timings = {k: [] for k in kernels}
    errors = []
    for case in range(CASES):
        integers, args = instance(n, case)
        # Scaling all utilities by SCALE and weights by 10n preserves the
        # winner. The reference's finite integer-valued sums are exact in
        # binary64 because the absolute sum is bounded by 11n*SCALE.
        reference = _dp(*integers)
        if not reference.is_integer() or reference != gap(*integers):
            raise ArithmeticError((n, case, "integer optimum mismatch"))
        exact = reference / (10 * n * SCALE)
        sequence = list(kernels)
        if case % 2:
            sequence.reverse()
        values = {}
        for key in sequence:
            values[key], elapsed = timed(kernels[key], args, reps[key])
            timings[key].append(elapsed)
        error = max(
            abs(values["linear"] - values["dp"]),
            abs(values["linear"] - exact),
            abs(values["dp"] - exact),
        )
        if not error <= 1e-12:
            raise ArithmeticError((n, case, "float mismatch", error))
        errors.append(error)
    row = dict(n=n, cases=CASES, levels=3 * n - 7)
    for key, samples in timings.items():
        qs = quantiles(samples, n=4, method="inclusive")
        row[key + "_us"] = median(samples)
        row[key + "_q25_us"] = qs[0]
        row[key + "_q75_us"] = qs[2]
        row[key + "_repeats"] = reps[key]
    row["speedup"] = row["dp_us"] / row["linear_us"]
    row["max_abs_error"] = max(errors)
    return row


def document(rows):
    lines = [
        "# 两个删除决策之间的差值计算耗时",
        "",
        f"每个规模生成 {CASES} 组独立合成输入。比较 linear_gap.gap 和 box_regret._dp 的单次有符号最优差值计算，关闭路径追踪。只计入两个函数本身的工作，包含 DP 网格构造。输入生成、归档构造、分层、候选枚举、剪枝、模型拟合和数值核验均在计时外。",
        "",
        "设两个决策各删除两组，且删除组互不重合。第 0 层的上下界均为 0。两个单调前缀 a、b 在第 1 至 n−2 层分别采用递增的专属分数，末两层持平。共享模型的下界为 0，第 1 至 n−4 层的上界 h 按抽样顺序给出，其余层为 0。h 表示恰好该层的上界，无须单调。正分数从 1 至 2²⁰−1 无放回均匀抽取后除以 2²⁰。每个实例的 DP 网格有 3n−7 个不同断点，代表断点密集的情形。真实分数重复时网格可能小得多。",
        "",
        f"使用 Python Random，种子为 {SEED} × 10⁷ + 1000n + t，t 从 0 到 {CASES - 1}。权重为前 n 层各 1/n，最后一层 0.1。将分数乘 2²⁰、权重乘 10n 后，两个算法在 {len(rows) * CASES} 个实例上的整数最优值逐项严格相等。DP 的有限累计绝对值至多为 11n × 2²⁰，小于 2⁵³。浮点运行两两及相对整数基准的最大绝对误差为 {max(r['max_abs_error'] for r in rows):.3g}。",
        "",
        "每个规模另用一个实例预热，再逐个实例交替执行两种方法的先后顺序。单进程计时，临时关闭循环垃圾回收。每个实例的线性算法连续执行 max(1, ⌊2048/n⌋) 次，DP 连续执行 max(1, ⌊4096/n²⌋) 次，用 perf_counter_ns 测量整批耗时后除以次数。表中为各实例单次耗时的中位数，括号内为四分位区间。比值是 DP 中位数除以线性算法中位数，仅适用于这一层计算。",
        "",
        "| n | 线性算法 μs | 网格 DP μs | 中位数比值 |",
        "|---:|---:|---:|---:|",
    ]
    for r in rows:
        cells = [
            f"{r[k + '_us']:.2f} ({r[k + '_q25_us']:.2f}–{r[k + '_q75_us']:.2f})"
            for k in ("linear", "dp")
        ]
        lines.append(f"| {r['n']} | {cells[0]} | {cells[1]} | {r['speedup']:.2f} |")
    first, last = rows[0], rows[-1]
    lines.extend(
        [
            "",
            f"从 n={first['n']} 到 n={last['n']}，线性算法中位耗时变为原来的 {last['linear_us'] / first['linear_us']:.1f} 倍，网格 DP 变为原来的 {last['dp_us'] / first['dp_us']:.1f} 倍。每个实例只比较一对已给定的决策。这些测量无法推断整个搜索流程的加速幅度。",
            "",
            f"在 Icomp 下运行 `..\\venv\\Scripts\\python.exe -B code\\time_gap.py` 即可复测。实验使用 {platform.python_implementation()} {platform.python_version()}，{platform.system()}，{platform.processor()}。机器负载会影响耗时。用于绘图的未舍入统计量见 gap_time.csv。",
        ]
    )
    for name in ("linear_gap.py", "box_regret.py"):
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        lines.append(f"\n{name} 的 SHA-256 为 `{digest}`。")
    return "\n".join(lines) + "\n"


def main():
    rows = []
    enabled = gc.isenabled()
    gc.disable()
    try:
        for n in SIZES:
            row = run_size(n)
            print(row, flush=True)
            rows.append(row)
    finally:
        if enabled:
            gc.enable()
    with (OUT / "gap_time.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "gap_time.md").write_text(document(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
