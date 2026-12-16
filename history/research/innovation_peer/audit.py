"""Offline check of the entire exchange path. Does not participate in selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from research.adaptive_peer.diagnostic import moments
from research.fused_peer.selector import prepare, select_v4
from research.innovation_peer.benchmark import COUNTS, panels, registry
from research.innovation_peer.report import EPS, load_arms, table
from research.innovation_peer.test_selector import reference


def objective(x, y, task, seed, base):
    """Full-support ridge optimum on the selector sample via the dual system."""
    scaled, *_ = moments(x, y, task, seed, support=base)
    m = scaled.shape[1]
    rows = np.arange(m, dtype=np.int64)
    if len(y) > m:
        prepare().sample_rows(len(y), m, seed, rows.ctypes.data)
    target = y[rows].astype(float)
    if task == "classification":
        target = np.eye(len(np.unique(target)))[np.unique(target, return_inverse=True)[1]]
    else:
        target = (target / target.std())[:, None]
    target -= target.mean(axis=0)
    penalty = np.sqrt(m)
    z = scaled * np.sqrt(m + penalty)

    def loss(cols):
        design = z[cols]
        kernel = design.T @ design + penalty * np.eye(m)
        return penalty * np.sum(target * solve(kernel, target, assume_a="pos"))

    return loss


def audit(arms):
    v4, v7 = arms["v4"], arms["v7"]
    active = set(v7.index[v7.activated.eq(1)])
    for case, i, panel in registry.inputs(active):
        row = v7.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Archived input mismatch at {i}")
        x = case.selection_X()
        base = select_v4(x, case.y, task=case.task, seed=case.seed)[0]
        trail = []
        cols, counts = reference(x, case.y, case.task, case.seed, trail)
        if (panels.bench.digest(cols) != row.cols_sha or panels.bench.digest(base) != v4.at[i, "cols_sha"]
                or counts != tuple(int(row[field]) for field in COUNTS)):
            raise ValueError(f"Independent refit differs from the native selection at {i}")
        if not trail:
            continue
        loss = objective(x, case.y, case.task, case.seed, base)
        before = initial = loss(base)
        score = start = v4.at[i, "score"]
        for t, (drop, add, margin, threshold) in enumerate(trail, 1):
            base = np.sort(np.where(base == drop, add, base))
            after = loss(base)
            current = float(case.score(*case.predict(base)))
            if not np.isfinite([before, after, current]).all() or margin <= threshold:
                raise ValueError(f"Invalid path at {i}, exchange {t}")
            if t == len(trail) and (not np.array_equal(base, cols) or abs(current - row.score) > EPS):
                raise ValueError(f"Final path does not reproduce timed prediction at {i}")
            yield dict(case_id=i, panel=panel, cohort=row.cohort, dataset=row.dataset, seed=row.seed,
                       metric=row.metric, p=row.p, k=row.k, step=t, exchanges=len(trail), drop=drop, add=add,
                       conditional_margin=margin, threshold=threshold, ridge_before=before, ridge_after=after,
                       ridge_gain=before-after, cumulative_ridge_gain=initial-after, score_before=score,
                       score_after=current, step_delta=current-score, cumulative_delta=current-start)
            before, score = after, current


def counts(x):
    return f"{(x > EPS).sum()} / {(abs(x) <= EPS).sum()} / {(x < -EPS).sum()}"


def run(folder):
    arms = load_arms(folder / "paired.csv")
    v7 = arms["v7"]
    data = pd.DataFrame(audit(arms))
    if len(data) != v7.exchanged.sum() or data.case_id.nunique() != v7.exchanged.gt(0).sum():
        raise ValueError("Missing exchanges")
    data.to_csv(folder / "exchanges.csv", index=False)
    first, last = data[data.step.eq(1)], data[data.step.eq(data.exchanges)]
    extra = data[data.step.gt(1)]
    later = extra.groupby("case_id")[["ridge_gain", "step_delta"]].sum()
    lines = ["# 逐次换列复核", "",
             f"对启动重排的 {v7.activated.sum()} 组配置，独立实现逐列重拟合增广最小二乘，"
             "核对最终列集和五项计数。初始列集、初始投票和抽样沿用 V4。"
             f"其中 {len(first)} 组发生换列，共 {len(data)} 次。", "",
             "每次换列后，分别计算选择器抽样行上整个 K 列集合的最优岭目标，以及原预测模型在测试集上的得分。"
             "完整岭目标通过对偶方程求解，目标下降记正。表中首末两行均以 V4 为参照。"
             "测试分数只用于事后诊断，未参与选择或停止。此复核不计入算法运行时间。", ""]
    def describe(label, g, a="ridge_gain", b="step_delta"):
        return [label, len(g), counts(g[a]), counts(g[b]), int(((g[a] > EPS) & (g[b] < -EPS)).sum())]

    table(lines, ["比较", "数量", "完整岭目标改善 / 平 / 变差", "测试得分胜 / 平 / 负", "目标改善且测试退步"],
          [describe("第一次换列", first), describe("第二次起逐次", extra),
           describe("最终相对第一次换列（多次换列组）", later),
           describe("最终相对初选", last, "cumulative_ridge_gain", "cumulative_delta")])
    lines.extend(["", "## 各数据集相对 V4 的变化", "",
                  "同一数据集和指标下仅汇总发生换列的配置。得分差为相对初选的平均值，按配置等权。", ""])
    rows = []
    for (name, metric), g in data.groupby(["dataset", "metric"]):
        start = g[g.step.eq(1)]
        end = g[g.step.eq(g.exchanges)]
        rows.append([name, metric, len(end), len(g), f"{start.cumulative_delta.mean():+.6f}",
                     f"{end.cumulative_delta.mean():+.6f}", counts(end.cumulative_delta)])
    table(lines, ["数据集", "指标", "换列组数", "换列次数", "第一次换列", "最终", "最终胜 / 平 / 负"], rows)
    lines.extend(["[逐次换列明细](exchanges.csv)", ""])
    (folder / "audit.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    with threadpool_limits(1):
        run(parser.parse_args().evidence)
