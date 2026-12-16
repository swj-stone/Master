"""Replay V9's active decisions, bound the objective and ablate incoming ranks offline."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.benchmark import COUNTS, panels, registry
from research.consensus_peer.report import EPS, load_arms, table, wtl
from research.consensus_peer.selector import select_v9
from research.consensus_peer.test_selector import reference


DRAWS = 16


def certificate(cols, trace):
    """For each feasible number of swaps, bound the gain by two order statistics."""
    base, gain, fee = trace["base"], trace["gain"], trace["margin"]
    removable, outside, cap = trace["candidates"], trace["outside"], trace["budget"]
    drop = np.setdiff1d(base, cols)
    add = np.setdiff1d(cols, base)
    if (len(add) != len(drop) or len(add) > cap or not np.isin(drop, removable).all()
            or not np.isin(add, outside).all()):
        raise ValueError("Infeasible exchange")
    obtained = gain[add].sum() - gain[drop].sum() - len(add)*fee
    returns = np.sort(gain[outside])[::-1][:cap]
    costs = np.sort(gain[removable])[:cap]
    bounds = np.r_[0., np.cumsum(returns) - np.cumsum(costs) - fee*np.arange(1, cap+1)]
    if not np.isclose(obtained, bounds.max(), atol=1.e-8, rtol=1.e-9):
        raise ValueError("Objective upper bound not attained")
    return drop, obtained, bounds.max()


def replay(arms):
    v9 = arms["v9"]
    needed = set(v9.index[v9.adaptive.eq(1)])
    for case, i, panel in registry.inputs(needed):
        row = v9.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        x, trace = case.selection_X(), {}
        chosen, counts = select_v9(x, case.y, task=case.task, seed=case.seed)
        cols, ref = reference(x, case.y, case.task, case.seed, trace=trace)
        if (not np.array_equal(chosen, cols) or any(counts[k] != row[k] for k in COUNTS)
                or any(counts[k] != v for k, v in ref.items()) or not ref["adaptive"]
                or panels.bench.digest(chosen) != row.cols_sha
                or panels.bench.digest(trace["base"]) != arms["v4"].at[i, "cols_sha"]):
            raise ValueError(f"Replay failed at {i}")
        drop, obtained, bound = certificate(chosen, trace)
        kept = np.setdiff1d(trace["base"], drop)
        outside = trace["outside"]
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}

        def evaluate(incoming):
            support = np.union1d(kept, incoming)
            key = panels.bench.digest(support)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(support)))
            if len(support) != row.k or not np.isfinite(cache[key]):
                raise ValueError(f"Invalid control at {i}")
            return cache[key]

        rank = np.lexsort((outside, -trace["marginal"][outside]))
        marginal = evaluate(outside[rank[:len(drop)]])
        # Keep the same ordering, truncating the number of accepted swaps.
        incoming = outside[np.lexsort((outside, -trace["gain"][outside]))]
        outgoing = drop[np.lexsort((-drop, trace["gain"][drop]))]

        def prefix(size):
            # evaluate() already includes every incumbent that survives the full exchange.
            return evaluate(np.r_[incoming[:size], outgoing[size:]])

        if abs(prefix(len(drop)) - row.score) > EPS or abs(prefix(0) - arms["v4"].at[i, "score"]) > EPS:
            raise ValueError(f"Prefix reconstruction differs at {i}")
        rng = np.random.default_rng([867901, i, int(case.seed)])
        draws = [evaluate(rng.choice(outside, len(drop), replace=False)) for _ in range(DRAWS)]
        yield dict(case_id=i, panel=panel, cohort=row.cohort, dataset=row.dataset, metric=row.metric, seed=case.seed,
                   p=row.p, k=row.k, anchors=row.anchors, budget=row.budget, exchanged=row.exchanged,
                   margin=trace["margin"], objective_gain=obtained, upper_bound=bound,
                   v9=row.score, v4=arms["v4"].at[i, "score"], v6=arms["unadjusted"].at[i, "score"],
                   first=prefix(min(len(drop), 1)), quarter=prefix((len(drop)+3)//4),
                   marginal=marginal, random_median=np.median(draws),
                   **{f"draw_{j}": v for j, v in enumerate(draws)})


def describe(data):
    changed = data[data.exchanged.gt(0)]
    gap = (data.upper_bound - data.objective_gain).abs().max()
    lines = ["# 换列目标与换入列的检验", "",
             f"426 组中有 {len(data)} 组形成合成同伴，其中 {len(changed)} 组换入了 {changed.exchanged.sum()} 列。"
             "复用 V4 初选、抽样行和初选排序的并列处理，用 NumPy 重新标准化，"
             "通过增广最小二乘拟合合成同伴，逐组核对列集、代表列和计数。"
             f"计算所有可行换列数量对应的目标增量上界，实际增量与最大上界的绝对差最多为 {gap:.3g}。"
             "上界限于固定合成同伴、固定列数和允许移除的列，约束训练样本上的代理目标。", "",
             "以下只比较合成同伴确实改变 V4 初选的配置。固定 V9 删掉的列和换入数量，从初选之外的列中"
             "分别按训练样本的边际得分排序补齐，或均匀无放回抽取。"
             f"随机补齐每组抽 {DRAWS} 次，先在组内取测试得分中位数。"
             "这两个对照检验换入列的价值，与从全部列中选 K 列的正式基线分开。"
             "同一输入和列集复用已核对的预测得分，其余列集用原预测器重训。无额外计时。", ""]
    table(lines, ["对照", "配置", "V9 胜 / 平 / 负", "得分升 / 降至少 0.02"], (
        [title, len(changed), wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}"]
        for key, title in (("v4", "保留初选"), ("v6", "V6 未校正"), ("marginal", "边际补齐"),
                           ("random_median", "随机补齐中位数")) for d in [changed.v9 - changed[key]]))
    lines.extend(["## 换列数量对结果的影响", "",
                  "第一轮看到大批换列后的光谱退步，追加以下事后诊断。对至少换两列的配置，"
                  "按原增量顺序仅执行首对或前四分之一（向上取整），未执行的交换保留原列。"
                  "比较每种策略与保留 V4 初选的得分差。该诊断未用于确定正式版本的换列数。", ""])
    multi = data[data.exchanged.ge(2)]
    table(lines, ["范围", "配置", "首对 vs V4", "前四分之一 vs V4", "全部 vs V4", "全部 vs 首对", "全部 vs 前四分之一"], (
        [label, len(g), wtl(g["first"]-g.v4), wtl(g.quarter-g.v4), wtl(g.v9-g.v4),
         wtl(g.v9-g["first"]), wtl(g.v9-g.quarter)]
        for label, g in (("全部", multi), ("光谱", multi[multi.cohort.eq("spectra")]),
                         ("其他", multi[multi.cohort.ne("spectra")]))))
    lines.extend(["## 实际换列的数据集", "", "各列为配置内计算得分后按数据集和指标取平均，含仅换一列的配置。", ""])
    table(lines, ["数据集", "指标", "配置", "换入列总数", "V9", "V4", "V6", "仅首对", "前四分之一", "边际补齐", "随机补齐"], (
        [name, metric, len(g), g.exchanged.sum(),
         *(f"{g[k].mean():.5f}" for k in ("v9", "v4", "v6", "first", "quarter", "marginal", "random_median"))]
        for (name, metric), g in changed.groupby(["dataset", "metric"])))
    lines.extend(["[逐组上界与每次随机补齐的结果](audit.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    active = arms["v9"].query("adaptive == 1")
    data = pd.DataFrame(replay(arms))
    if data.case_id.duplicated().any() or set(data.case_id) != set(active.index):
        raise ValueError("Incomplete audit")
    data.to_csv(folder / "audit.csv", index=False)
    (folder / "audit.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} active cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    with threadpool_limits(1):
        run(parser.parse_args().evidence)
