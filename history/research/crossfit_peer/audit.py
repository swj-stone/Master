"""Offline exchange-count and direction controls for V8, without using test labels to select."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.crossfit_peer.benchmark import COUNTS, panels, registry
from research.crossfit_peer.report import EPS, load_arms, table, wtl
from research.crossfit_peer.test_selector import reference


DRAWS = 32


def replay(arms):
    v8 = arms["v8"]
    needed = set(v8.index[v8.checked.gt(0)])
    for case, i, panel in registry.inputs(needed):
        row = v8.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        trace = {}
        chosen, counts = reference(case.selection_X(), case.y, case.task, case.seed, trace)
        if tuple(row[k] for k in COUNTS) != counts:
            raise ValueError(f"Validation counts differ at {i}: {counts}")
        base, proposal = trace["base"], trace["proposed"]
        cache = {}
        for name, cols in [("v4", base), ("unadjusted", proposal), ("v8", chosen)]:
            if panels.bench.digest(cols) != arms[name].at[i, "cols_sha"]:
                raise ValueError(f"Reconstructed support differs at {i} for {name}")
            cache[cols.tobytes()] = arms[name].at[i, "score"]

        def score(which):
            drop, add = trace["outgoing"][which], trace["incoming"][which]
            cols = np.union1d(np.setdiff1d(base, drop, assume_unique=True), add)
            key = cols.tobytes()
            if key not in cache:
                cache[key] = float(case.score(*case.predict(cols)))
                if len(cols) != len(base) or not np.isfinite(cache[key]):
                    raise ValueError(f"Invalid control at {i}")
            return cache[key]

        forward = np.flatnonzero(trace["forward"])
        prefix = np.arange(row.accepted)
        actual = np.flatnonzero(trace["forward"] & trace["backward"])
        # These controls only examine the pairing rule. Each one receives
        # the number of accepted exchanges for free, as estimated by V8.
        rng = np.random.default_rng([865701, i, int(case.seed)])
        samples = [score(rng.choice(row.proposed, row.accepted, replace=False)) for _ in range(DRAWS)]
        raw = case.X.data if sparse.issparse(case.X) else case.X
        missing = int((~np.isfinite(raw)).sum())
        yield dict(case_id=i, panel=row.panel, cohort=row.cohort, dataset=row.dataset,
                   imputation=case.impute, nonfinite_before_selection=missing,
                   seed=case.seed, metric=row.metric, k=row.k, p=row.p, proposed=row.proposed,
                   forward_passed=len(forward), accepted=row.accepted,
                   matches_prefix=np.array_equal(prefix, actual),
                   v4=arms["v4"].at[i, "score"], unadjusted=arms["unadjusted"].at[i, "score"],
                   v8=row.score, forward=score(forward), prefix=score(prefix),
                   random_median=np.median(samples),
                   **{f"draw_{j}": v for j, v in enumerate(samples)})


def describe(data):
    part = data[data.accepted.between(1, data.proposed - 1)]
    labels = {"v4": "初选 V4", "unadjusted": "接受全部提议 V6", "forward": "仅正向复核",
              "prefix": "同数量按原投票顺序", "random_median": "同数量随机的得分中位数"}
    lines = ["# 双向复核与减少换列数的影响", "",
             f"在实际复核的 {len(data)} 组配置中，独立实现逐列重拟合增广最小二乘，直接计算验证平方误差。"
             "初选与提议来自原 V4、V6。每组最终列集、五项计数均与原生 V8 一致。"
             f"共 {data.proposed.sum()} 对提议，正向复核通过 {data.forward_passed.sum()} 对，"
             f"双向均通过 {data.accepted.sum()} 对。", "",
             f"选列预处理前，{data.nonfinite_before_selection.eq(0).sum()} 组训练矩阵的元素全部有限。"
             "复核的两批训练行互不重叠，但共享基准提供的输入及初始提案。", "",
             "仅正向复核用第一批训练行拟合，在第二批训练行评估。另两个对照直接取得 V8 的换列数，"
             "分别取排在最前面的提议，以及从提议中等概率无放回抽取相同数量。"
             f"随机对照每组重复 {DRAWS} 次，使用得分中位数。每种方法均保留 K 列。"
             "此处的随机单位是 V6 的换列提议，与正式计时的随机选列不同。", "",
             "每组按 V8 的测试得分减对照得分统计，绝对差不超过 10⁻¹² 计平。"
             "部分接受组排除全部接受或全部拒绝的配置。后两种情形无法区分同数量的排序方法。"
             "仅复用相同列集的预测得分，新增列集用原模型拟合。"
             "这些事后对照不计入正式耗时，也不用于修改选择器。", ""]
    table(lines, ["范围", "组数", "对照", "V8 胜 / 平 / 负", "增 / 降至少 0.02"], (
        [label, len(g), title, wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}"]
        for label, g in (("实际复核", data), ("部分接受", part))
        for key, title in labels.items() for d in [g.v8 - g[key]]))
    lines.extend(["## 各数据集上的复核结果", "",
                  "仅统计实际复核的配置。按数据集及指标取平均得分。最后一列先在每个配置取随机中位数，再平均。", ""])
    table(lines, ["数据集", "指标", "组数", "提议 / 正向通过 / 双向通过", "V4", "V6", "V8", "仅正向",
                  "同数量原排序", "同数量随机"], (
        [name, metric, len(g), f"{g.proposed.sum()} / {g.forward_passed.sum()} / {g.accepted.sum()}",
         *(f"{g[k].mean():.5f}" for k in ("v4", "unadjusted", "v8", "forward", "prefix", "random_median"))]
        for (name, metric), g in data.groupby(["dataset", "metric"])))
    lines.extend(["[逐组结果与随机抽样得分](audit.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    data = pd.DataFrame(replay(arms)).sort_values("case_id")
    if not data.case_id.is_unique or len(data) != arms["v8"].checked.gt(0).sum():
        raise ValueError("Incomplete proposal coverage")
    data.to_csv(folder / "audit.csv", index=False)
    (folder / "audit.md").write_text(describe(data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    with threadpool_limits(1):
        run(parser.parse_args().evidence)
