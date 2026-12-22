"""Standalone decision costs on the fixed eight-group discovery tables.

Run from Icomp with ../venv/Scripts/python.exe -B code/time_six.py.
No estimator, frontier evaluation or test utility is used.
"""

import csv
import gc
import hashlib
import json
import platform
from itertools import combinations
from math import comb, fsum
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

from anchor import VARIANTS, harmful_width, order_by_risk
from availability import Archive

ROOT = Path(__file__).resolve().parents[1] / "analysis"
OUT = ROOT / "all_metrics"
N, FULL, EPS = 8, 255, 1e-12
BITS = tuple(1 << i for i in range(N))
PAIRS = tuple((i, j, BITS[i] | BITS[j]) for i, j in combinations(range(N), 2))
PRE = tuple(tuple(m for m in range(256) if not m & b) for b in BITS)
WEIGHT = tuple(1 / (N * comb(N - 1, m.bit_count())) for m in range(255))
OLD = (
    "random",
    "minpi",
    "neg_width",
    "min_delta",
    "shapley",
    "banzhaf",
    "loo",
    "order0",
    "order1",
    "bound",
    "joint",
)
METHODS = (*OLD, "best6", "sfs", *VARIANTS)
BATCHES = 7


def best_pairs(cost):
    optimum = min(cost)
    return [pair for (_, _, pair), x in zip(PAIRS, cost) if x <= optimum + EPS]


def greedy(scores, method):
    """Compute only the first six positions of the required order."""
    current = 0
    active = list(range(N))
    histories = {i: [] for i in active}
    for depth in range(6 if method == "sfs" else 4):
        layer = {i: scores[current | BITS[i]] for i in active}
        if method != "sfs":
            base = scores[current]
            for i in active:
                histories[i].append((base, layer[i]))
            if depth == 3:
                quota = 0.95 * scores[FULL] if method == "single_quota" else None
                order = order_by_risk(histories, method, quota)
                current |= sum(BITS[i] for i in order[:3])
                break
        # The active list remains in increasing order. Exact ties favor lower IDs.
        chosen = max(active, key=layer.get)
        current |= BITS[chosen]
        active.remove(chosen)
        del histories[chosen]
    return [FULL ^ current]


def minpi(scores):
    quota = 0.95 * scores[FULL]
    values = []
    for b, row in zip(BITS, PRE):
        best = 1
        for s in row:
            change = (scores[s | b] >= quota) - (scores[s] >= quota)
            if change < best:
                best = change
                if best == -1:
                    break
        values.append(best)
    return values


def select(scores, method):
    """One method only. Fixed mask indices and combinatorial weights are shared."""
    if method == "random":
        return [m for _, _, m in PAIRS]
    if method == "best6":
        return best_pairs([-scores[FULL ^ m] for _, _, m in PAIRS])
    if method == "sfs" or method in VARIANTS:
        return greedy(scores, method)
    if method == "minpi":
        values = minpi(scores)
    elif method == "loo":
        base = scores[FULL]
        values = [base - scores[FULL ^ b] for b in BITS]
    elif method == "neg_width":
        values = [
            -harmful_width([(scores[s], scores[s | b]) for s in row])
            for b, row in zip(BITS, PRE)
        ]
    elif method == "min_delta":
        values = [
            min(scores[s | b] - scores[s] for s in row) for b, row in zip(BITS, PRE)
        ]
    elif method == "shapley":
        values = [
            fsum(WEIGHT[s] * (scores[s | b] - scores[s]) for s in row)
            for b, row in zip(BITS, PRE)
        ]
    elif method == "banzhaf":
        values = [
            fsum(scores[s | b] - scores[s] for s in row) / len(row)
            for b, row in zip(BITS, PRE)
        ]
    elif method in ("order0", "order1", "bound", "joint"):
        archive = Archive(scores, N)
        if method == "joint":
            return best_pairs([archive.loss(m) for _, _, m in PAIRS])
        if method == "order0":
            values = [archive.loss(b) for b in BITS]
        else:
            p, values = archive.profile(1)
            if method == "bound":
                return best_pairs(
                    [min(p[i] + values[j], p[j] + values[i]) for i, j, _ in PAIRS]
                )
    else:
        raise ValueError(method)
    return best_pairs([values[i] + values[j] for i, j, _ in PAIRS])


class Audit(dict):
    """Record unique score inputs in a separate, untimed pass."""

    def __init__(self, scores):
        super().__init__(scores)
        self.masks = set()

    def __getitem__(self, key):
        self.masks.add(key)
        return super().__getitem__(key)

    def items(self):
        for k in self:
            yield k, self[k]


def checked_selection(scores, method):
    traced = Audit(scores)
    chosen = select(traced, method)
    if (
        not chosen
        or len(chosen) != len(set(chosen))
        or any(m.bit_count() != 2 for m in chosen)
    ):
        raise ValueError("Expected one or more distinct deletion pairs")
    masks = len(traced.masks)
    fits = masks - int(0 in traced.masks)
    expected = {
        "random": (0, 0),
        "best6": (28, 28),
        "loo": (9, 9),
        "sfs": (33, 33),
        **dict.fromkeys(VARIANTS, (27, 26)),
        "single_quota": (28, 27),
    }
    if method != "minpi" and (masks, fits) != expected.get(method, (256, 255)):
        raise ArithmeticError((method, masks, fits))
    return chosen, masks, fits


def batch(scores, method, count, chosen):
    start = perf_counter_ns()
    for _ in range(count):
        result = select(scores, method)
    elapsed = perf_counter_ns() - start
    if result != chosen:
        raise ArithmeticError("Selection changed during timing")
    return elapsed / count


def measure(path, rng):
    source = path.read_bytes()
    plan = json.loads(source)
    scores = {int(m): u for m, u in plan["scores"].items()}
    if set(scores) != set(range(256)) or scores[FULL] <= 0:
        raise ValueError(f"Bad discovery table at {path}")
    verified = {m: checked_selection(scores, m) for m in METHODS}
    for m in OLD:
        if set(verified[m][0]) != set(plan["selected"][m]):
            raise AssertionError((path, m, verified[m], plan["selected"][m]))
    # Warm up and choose a bounded batch length targeting 1.5 ms per batch.
    repeats, samples = {}, {m: [] for m in METHODS}
    for method in METHODS:
        warm = batch(scores, method, 4, verified[method][0])
        repeats[method] = max(3, min(4096, round(1_500_000 / max(warm, 1))))
    for _ in range(BATCHES):
        for method in rng.sample(METHODS, len(METHODS)):
            ns = batch(scores, method, repeats[method], verified[method][0])
            samples[method].append(ns / 1000)
    rows = []
    for method in METHODS:
        chosen, masks, fits = verified[method]
        us = median(samples[method])
        rows.append(
            dict(
                dataset=plan["dataset"],
                fold=plan["fold"],
                method=method,
                median_us=us,
                median_ms=us / 1000,
                logical_masks=masks,
                nonempty_masks=fits,
                selected=json.dumps(chosen),
                calls_per_batch=repeats[method],
                batch_us=json.dumps(samples[method]),
                plan_sha256=hashlib.sha256(source).hexdigest(),
            )
        )
    return rows, plan["labels"]


def check_extra(rows, labels):
    checks = {}
    for name in ("orders", "choices"):
        path = OUT / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        records = {(r["dataset"], r["fold"]): r for r in data}
        if len(records) != len(data) or set(records) != set(labels):
            raise ValueError(f"Unexpected panel coverage in {path}")
        checks[name] = 0
        for row in rows:
            key, method = (row["dataset"], row["fold"]), row["method"]
            ref = records[key]
            if ref["labels"] != labels[key]:
                raise ValueError((key, "feature order mismatch"))
            if name == "orders" and method in ("sfs", *VARIANTS):
                order = ref["orders"][method]
                expected = {FULL ^ sum(BITS[i] for i in order[:6])}
            elif name == "choices" and method in ref["selected"]:
                expected = set(ref["selected"][method])
            else:
                continue
            if expected != set(json.loads(row["selected"])):
                raise AssertionError((key, method, expected, row["selected"]))
            checks[name] += 1
        if checks[name] < (250 if name == "orders" else 50):
            raise AssertionError(checks)
        if name == "choices" and not all("best6" in r["selected"] for r in data):
            raise ValueError("missing best6 choices")
    return checks


def summarize(rows, method):
    group = [r for r in rows if r["method"] == method]
    values = [r["median_us"] for r in group]
    qs = quantiles(values, n=100, method="inclusive")
    result = dict(
        method=method,
        rotations=len(values),
        median_us=median(values),
        q25_us=qs[24],
        q75_us=qs[74],
        p95_us=qs[94],
        min_us=min(values),
        max_us=max(values),
    )
    for key in ("logical_masks", "nonempty_masks"):
        counts = [r[key] for r in group]
        for label, fn in (("min", min), ("median", median), ("max", max)):
            result[f"{key}_{label}"] = fn(counts)
    return result


def write_csv(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rng, rows, labels = Random(731), [], {}
    paths = sorted((ROOT / "index").glob("*/*/plan.json"))
    if len(paths) != 50:
        raise ValueError("Expected 50 fixed panels")
    enabled = gc.isenabled()
    gc.disable()
    try:
        for path in paths:
            measured, names = measure(path, rng)
            rows.extend(measured)
            labels[measured[0]["dataset"], measured[0]["fold"]] = names
    finally:
        if enabled:
            gc.enable()
    checks = check_extra(rows, labels)
    summary = [summarize(rows, m) for m in METHODS]
    write_csv("selector_cost", rows)
    write_csv("selector_cost_summary", summary)
    report = dict(
        protocol="Decision only, from precomputed discovery scores to all tied deletion pairs. No modeling, loading, test scoring or frontier evaluation.",
        timing="Sequential perf_counter_ns. Four warmups, then seven shuffled batches per fold, aiming for 1.5 ms per batch within 3 to 4096 calls. Median microseconds per call within fold, then summarize 50 folds. Cyclic GC disabled during timing.",
        scope="Each logical mask is a distinct queried score. Nonempty masks are potential standalone fits, not fits performed. No model is trained here.",
        original_choices_checked=len(OLD) * len(labels),
        cross_checks=checks,
        python=platform.python_version(),
        processor=platform.processor(),
        quantiles="Linear interpolation at (sample size - 1) times probability",
        results=summary,
    )
    (OUT / "selector_cost.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# 固定八选六的单次决策开销",
        "",
        "计时从已载入的发现集分数表开始，到返回应删除的组对为止。每个方法单独计算，包含重建归档和提取所需指数。预先生成与数据无关的位掩码和组合权重。原表每折含 256 个子集，所有方法共享。这里没有重新拟合模型，也没有读取测试分数。",
        "",
        "下表给出 50 折的单次决策耗时分布。每折预热 4 次后，按固定随机种子 731 打乱方法先后顺序，连续进行 7 批。每批执行 3 至 4096 次，目标约 1.5 毫秒，取每批平均耗时的中位数。计时期间关闭循环垃圾回收。数值反映当前 Python 实现和机器负载，不能推断端到端训练耗时。",
        "",
        "| 方法 | 中位数 μs | 四分位区间 μs | P95 μs | 不同子集数 | 独立计算时非空子集数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        counts = []
        for k in ("logical_masks", "nonempty_masks"):
            a, b = s[k + "_min"], s[k + "_max"]
            counts.append(str(a) if a == b else f"{a}–{b}")
        lines.append(
            f"| {s['method']} | {s['median_us']:.3f} | {s['q25_us']:.3f}–{s['q75_us']:.3f} | {s['p95_us']:.3f} | {counts[0]} | {counts[1]} |"
        )
    lines.extend(
        [
            "",
            "子集数在计时外用相同决策函数逐项记录。非空子集数表示从零开始且每个非空子集单独拟合一次所需的模型数，空集直接用常量预测。此口径只覆盖决策所需的读取，未包含后续评估返回模型的成本。各行不能相加估算共享实验的开销。",
            "",
            "random 返回全部 28 个等概率组对。minpi 逐组扫描前驱，一旦发现负边际便停止该组，最多查 256 个子集。order0 用单组删除的直接损失。order1 和 bound 构造一阶剖面。joint 直接计算 28 个组对的发现集超体积损失。best6 只比较 28 个六组模型的原始发现集得分。所有最优并列的绝对容差为 1e-12。",
            "",
            "sfs 和四个锚点规则只生成选择前六位所需的结果。sfs 依次评估 8、7、6、5、4、3 个候选。锚点规则评估前四层、读取空集，再按第 4 层排名补足 6 组。single_quota 另读取全集。贪心同分时优先选择编号较小的组。",
            "",
            "原始 11 项选择逐折核对 index 中锁定的组对。其余选择另与 orders.json 的前六位和 choices.json 的已保存组对核对。精确验证数见 selector_cost.json。逐批数据见 selector_cost.csv。",
            "",
            "在 Icomp 内运行 `..\\venv\\Scripts\\python.exe -B code\\time_six.py` 可重新测量。",
        ]
    )
    (OUT / "selector_cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(checks)
    print("\n".join(lines[8:25]))


if __name__ == "__main__":
    main()
