"""Distinguish reductions in selector cost from changes in the predicted support."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.consensus_peer.report import load_arms as read_v9
from research.crossfit_peer.report import load_arms as read_v8
from research.guarded_peer.report import ARCHIVE, METHODS, eligible, load_arms, table


def primary_cost(folder, arms):
    path = folder / "raw-timings.csv.gz"
    spec = json.loads((folder / "protocol.json").read_text(encoding="utf8"))
    if sha256(path.read_bytes()).hexdigest() != spec["raw_sha256"]:
        raise ValueError("Changed raw timing file")
    raw = pd.read_csv(path, float_precision="round_trip")
    keys = ["case_id", "arm", "process"]
    if (raw.duplicated(keys + ["repeat"]).any() or not raw.arm.eq(raw.timed_arm).all()
            or len(raw) != 426*len(arms)*6 or not raw.select_ms.between(0, raw.total_ms).all()):
        raise ValueError("Unexpected timing records")
    clocks = {}
    for name, saved in (("actual", 0.), ("half", .5), ("free", 1.)):
        runs = raw.total_ms - saved*raw.select_ms
        clocks[name] = raw.assign(cost=runs).groupby(keys).cost.median().unstack()
    full = arms["full"]
    limit = full[["total_ms1", "total_ms2"]].to_numpy()
    for method, a in arms.items():
        if method == "full":
            continue
        ok = eligible(a, full)
        hits = {}
        for name, costs in clocks.items():
            pair = costs.xs(method, level="arm").loc[a.index, [1, 2]].to_numpy()
            if name == "actual" and not np.array_equal(pair, a[["total_ms1", "total_ms2"]].to_numpy()):
                raise ValueError(f"Cannot reproduce {method} medians")
            hits[name] = ok & (pair < limit).all(axis=1)
        if (not hits["actual"].equals(a.joint) or not (hits["actual"] <= hits["half"]).all()
                or not (hits["half"] <= hits["free"]).all()):
            raise ValueError(f"Inconsistent cost bounds for {method}")
        for scope, ids in (("all", a.index), ("wide", a.index[a.p.gt(2048)]),
                           ("spectra", a.index[a.cohort.eq("spectra")])):
            counts = {key: int(x.loc[ids].sum()) for key, x in hits.items()}
            qualified = int(ok.loc[ids].sum())
            yield dict(scope=scope, method=method, n=len(ids), **counts, eligible=qualified,
                       recoverable=counts["free"]-counts["actual"],
                       remaining=qualified-counts["free"], accuracy_or_width=len(ids)-qualified)


def variation(arms):
    old = [read_v8(ARCHIVE.parents[1] / "crossfit_peer/evidence/paired.csv"),
           read_v9(ARCHIVE / "paired.csv")]
    check = ["train_sha", "target_sha", "test_sha", "truth_sha", "k", "cols_sha", "pred_sha", "decision_sha"]
    for method, a in arms.items():
        if method == "full":
            continue
        row = dict(method=method)
        for j, prior in enumerate(old, 8):
            if method in prior:
                b = prior[method]
                if (not a[check].equals(b[check]) or
                        not np.allclose(a.score, b.score, rtol=0., atol=2e-12)):
                    raise ValueError(f"Changed control for {method} in V{j}")
                row[f"run{j}"] = int(b.joint.sum())
                row[f"flips{j}"] = int(b.joint.ne(a.joint).sum())
        row["run10"] = int(a.joint.sum())
        yield row


def describe(cost, runs):
    lines = ["# 选列成本和重复计时", "",
             "## 只优化选列最多能改变多少达标结果", "",
             "逐条计时把选列部分减半或扣除，再在每轮重新取三次中位数。保持全特征计时不变。"
             "仍要求实际删列、原指标损失不超过 0.02、两轮均比全特征快。"
             "后两种情形为假设计算，只反映固定列集和其余开销时的空间。"
             "末三列将当前未达标的配置分成互斥三类。", ""]
    for scope, label in (("all", "全部"), ("wide", "超过 2,048 列"), ("spectra", "光谱")):
        lines.extend([f"### {label}", ""])
        table(lines, ["方法", "实测达标", "假设选列减半", "假设选列免费", "可由选列提速挽回",
                      "免费仍慢或持平", "得分损失过大或全留"], (
            [METHODS[r.method], r.actual, r.half, r.free, r.recoverable, r.remaining, r.accuracy_or_width]
            for r in cost[cost.scope.eq(scope)].itertuples()))
    lines.extend(["## 同一方法重复计时", "",
                  "按历次完整实验运行批次列示。每次均核对输入、列数、列集、预测和得分。"
                  "末两列为本轮相对旧批次的达标状态发生变化的配置数，包含变好和变差。"
                  "三个批次的对照数量、执行顺序和主机状态可能有差异。"
                  "V10 只有本次实测，两轮计时之间的差异无法替代跨批次复测。", ""])
    def value(x):
        return "—" if pd.isna(x) else int(x)
    table(lines, ["方法", "V8 批次", "V9 批次", "V10 批次", "相对 V8 批次改变", "相对 V9 批次改变"], (
        [METHODS[r.method], value(r.run8), value(r.run9), r.run10, value(r.flips8), value(r.flips9)]
        for r in runs.itertuples()))
    lines.extend(["[成本分解](cost.csv) · [重复计时](runs.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    cost = pd.DataFrame(primary_cost(folder, arms))
    runs = pd.DataFrame(variation(arms))
    cost.to_csv(folder / "cost.csv", index=False)
    runs.to_csv(folder / "runs.csv", index=False)
    (folder / "sensitivity.md").write_text(describe(cost, runs), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
