"""Replay every attempted substitution with independent solves and equal-count controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.guarded_peer.audit import repeated
from research.guarded_peer.report import load_arms as read_original
from research.guarded_peer.sensitivity import primary_cost
from research.substitute_peer.benchmark import COUNTS, registry, panels
from research.substitute_peer.report import ARCHIVE, EPS, METHODS, load_arms, table, wtl
from research.substitute_peer.selector import DEFAULT_LIMIT, select_v11
from research.substitute_peer.test_selector import reference


def alternatives(trace, drop, add):
    """Hold the number of exchanges fixed, changing just one side of each pair."""
    eligible, n = trace["eligible"], len(add)
    for name, field in (("initial_drop", "initial"), ("vote_drop", "rank")):
        order = np.lexsort((-eligible, trace[field][eligible]))
        yield name, eligible[order[:n]], add
    yield "initial_add", drop, trace["outside"][:n]


def replay(arms, steps):
    v11, v10 = arms["v11"], arms["v10"]
    wanted = set(v11.index[v11.attempted.eq(1)])
    for case, i, panel in registry.inputs(wanted):
        row = v11.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        x, trace = case.selection_X(), {}
        kw = dict(task=case.task, seed=case.seed)
        native, info = select_v11(x, case.y, **kw)
        chosen, details = reference(x, case.y, **kw, trace=trace)
        if (not np.array_equal(chosen, native) or any(row[h] != info[h] for h in COUNTS)
                or any(info[h] != val for h, val in details.items())
                or panels.bench.digest(chosen) != row.cols_sha
                or panels.bench.digest(trace["base"]) != v10.at[i, "cols_sha"]):
            raise ValueError(f"Path mismatch at {i}")
        base, initial = trace["base"], trace["initial"]
        n = len(trace["log11"])
        if n != row.exchanged or len(trace["swaps11"]) != n:
            raise ValueError(f"Wrong exchange count at {i}")
        for j, (drop, add, gain, cost, err) in enumerate(trace["log11"], 1):
            if gain <= trace["fee"] or cost > trace["noise"] or err > DEFAULT_LIMIT:
                raise ValueError(f"Improper accepted step at {i}, {j}")
            steps.append(dict(case_id=i, dataset=row.dataset, step=j, removed=drop, incoming=add,
                              gain=gain, cost=cost, fraction=err, noise=trace["noise"], fee=trace["fee"]))
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}

        def test(cols):
            key = panels.bench.digest(cols)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(cols)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}")
            return cache[key]

        drop = np.setdiff1d(base, chosen)
        add = np.setdiff1d(chosen, base)
        kept = np.intersect1d(base, chosen)
        eligible = trace["eligible"]
        # A tolerance of one is non-binding: fitting with all coefficients
        # zero already gives residual sum of squares at most m.
        loose = select_v11(x, case.y, limit=1., **kw)[0]
        if (len(kept) != row.k-n or len(loose) != row.k or not np.isin(drop, eligible).all()
                or not np.isin(add, trace["outside"]).all()):
            raise ValueError(f"Infeasible substitution at {i}")
        rec = dict(case_id=i, dataset=row.dataset, panel=panel, cohort=row.cohort, metric=row.metric,
                   seed=case.seed, p=row.p, k=row.k, budget=row.budget, enabled=row.replaced, swaps=n,
                   eligible=len(eligible), local=len(trace["local"]), candidates=len(trace["outside"]),
                   best_incoming=initial[trace["outside"][0]], fee=trace["fee"],
                   near_copies=repeated(trace["z"], kept, add),
                   v10=v10.at[i, "score"], v11=row.score, after_drop=test(kept),
                   loose=test(loose), loose_changed=int(not np.array_equal(loose, chosen)),
                   loose_swaps=len(np.setdiff1d(loose, base)), loose_only=int(n == 0 and not np.array_equal(loose, base)))
        for name, remove, insert in alternatives(trace, drop, add):
            cols = np.union1d(np.setdiff1d(base, remove), insert)
            if len(cols) != row.k or len(np.setdiff1d(cols, base)) != n:
                raise ValueError(f"Wrong size for {name} at {i}")
            rec[name] = test(cols)
            rec[name+"_changed"] = int(not np.array_equal(cols, chosen))
        yield rec


def describe(data, steps, cost):
    changed = data[data.swaps.gt(0)]
    lines = ["# V11 可替代性复核与计算成本", "",
             f"V10 没有可删除列且外部名单非空的配置共 {len(data)} 组，"
             f"其中 {data.enabled.sum()} 组通过初筛，{len(changed)} 组实际换列，共 {len(steps)} 对。"
             "复用抽样行和 V4 初选，对每个进入局部搜索的配置用增广最小二乘重新拟合。"
             "每一步逐一计算重建误差、删除代价和可行列对的目标差。"
             "所有尝试的最终列集与计数经独立解法复现。逐步交换记录来自独立解法，原生内核只记录最终列集及计数。"
             "若在建立局部模型前退出，表中的局部列与可检查列记为零。"
             "初筛未通过或后续未接受列对时均保留 V10 的结果。", "",
             "用测试标签对已确定的列集评分，重复列集沿用归档分数。"
             "只删除不补入的得分用于区分删列与换入的影响，此时模型列数也发生变化。"
             "近似重复是指一列与保留下来的任一列或列号更小的换入列之间，"
             "训练样本相关系数绝对值达到 0.95。该统计覆盖整个列集，范围比局部去重更大。", ""]
    table(lines, ["编号", "数据集", "指标", "K", "局部列", "可检查列", "实际交换", "近似重复", "V10",
                  "仅删除", "V11", "V11 减 V10"], (
        [r.case_id, r.dataset, r.metric, r.k, r.local, r.eligible, r.swaps, r.near_copies, f"{r.v10:.5f}",
         f"{r.after_drop:.5f}", f"{r.v11:.5f}", f"{r.v11-r.v10:+.5f}"] for r in data.itertuples()))
    lines.extend(["## 单独检验重建误差上限和列对选择", "",
                  "第一行保留其他步骤，将重建误差上限放宽到 1，换列数由算法决定。"
                  "其余三行只看 V11 实际换列的配置，固定换列数。"
                  "前两种移出规则保留 V11 的换入列，从相同的可检查名单中选择要删的列。"
                  "最后一种保留 V11 的移出列，从外部名单按最初得分补齐。"
                  "胜平负按 V11 减对照的得分统计，绝对差不超过 10⁻¹² 计平。", ""])
    table(lines, ["对照", "配置", "列集不同", "V11 胜 / 平 / 负", "增 / 降至少 0.02"], (
        [name, len(g), g[key+"_changed"].sum(), wtl(diff),
         f"{(diff >= .02-EPS).sum()} / {(diff <= -.02+EPS).sum()}"]
        for key, name in (("loose", "放宽重建上限"), ("initial_drop", "移出初始条件增益最低列"),
                          ("vote_drop", "移出 V4 得分最低列"), ("initial_add", "换入初始条件增益最高列"))
        for g in [data if key == "loose" else changed] for diff in [g.v11-g[key]]))
    lines.extend(["## 假设选列更快", "",
                  "这里将每条计时的选列部分减半或扣除，在每个进程内重新取中位数，其他耗时固定。"
                  "全特征参照保持不变。以下为基于本次计时的敏感性分析。", ""])
    table(lines, ["方法", "三项实测", "假设选列减半", "假设选列免费", "仍慢或持平", "超出损失上限或全留"], (
        [METHODS[r.method], r.actual, r.half, r.free, r.remaining, r.accuracy_or_width]
        for r in cost[cost.scope.eq("all")].itertuples()))
    lines.extend(["[复核明细](audit.csv) · [逐次交换](steps.csv) · [成本分解](cost.csv)", ""])
    return "\n".join(lines)


def seed_cases(ref, changed):
    for case, i, panel in registry.inputs(set(changed.case_id)):
        if panel != ref.at[i, "panel"] or panels.input_hashes(case) != tuple(ref.loc[i, list(panels.HASHES)]):
            raise ValueError(f"Changed data at {i}")
        for row in changed[changed.case_id.eq(i)].itertuples():
            trace = {}
            chosen, _ = reference(case.selection_X(), case.y, case.task, row.seed, trace=trace)
            base = trace["base"]
            drop, add = np.setdiff1d(base, chosen), np.setdiff1d(chosen, base)
            if (panels.bench.digest(chosen) != row.cols_v11 or panels.bench.digest(base) != row.cols_v10
                    or not len(add) == row.exchanged == len(drop)):
                raise ValueError(f"Independent replay differs at {i}, {row.seed}")
            record = dict(case_id=i, seed=row.seed, dataset=row.dataset, metric=row.metric,
                          k=row.k, swaps=len(add), v10=row.score_v10, v11=row.score_v11,
                          duplicates=repeated(trace["z"], np.setdiff1d(base, drop), add))
            for name, remove, insert in alternatives(trace, drop, add):
                cols = np.union1d(np.setdiff1d(base, remove), insert)
                if len(cols) != row.k or len(np.setdiff1d(cols, base)) != len(add):
                    raise ValueError(f"Wrong size for {name} at {i}, {row.seed}")
                key = panels.bench.digest(cols)
                score = row.score_v11 if key == row.cols_v11 else float(case.score(*case.predict(cols)))
                if not np.isfinite(score):
                    raise ValueError(f"Invalid {name} score at {i}, {row.seed}")
                record[name] = score
                record[name + "_changed"] = int(key != row.cols_v11)
            yield record


def seed_audit(folder):
    from research.substitute_peer.stability import INDEX, SEEDS

    ref = load_arms(folder / "paired.csv")["v11"].drop_duplicates(list(panels.HASHES))
    frame = pd.read_csv(folder / "stability.csv", keep_default_na=False, na_values=[""],
                        float_precision="round_trip")
    expected = pd.MultiIndex.from_product([ref.index, SEEDS])
    if not frame.set_index(INDEX).sort_index().index.equals(expected):
        raise ValueError("Incomplete seed comparison")
    changed = frame[frame.cols_v10.ne(frame.cols_v11)]
    with threadpool_limits(1):
        data = pd.DataFrame(seed_cases(ref, changed))
    if not data.set_index(INDEX).sort_index().index.equals(changed.set_index(INDEX).sort_index().index):
        raise ValueError("Missing substitution comparison")
    lines = ["# 换列规则在其他选列种子上的表现", "",
             f"332 份输入各使用 8 个选列种子。只复核 V11 相比 V10 实际发生换列的 {len(data)} 次，"
             f"涉及 {data.case_id.nunique()} 份输入。沿用[原配置消融](audit.md)的三个规则，"
             "保持每次的交换数量、候选名单和最终预测器不变。用独立最小二乘重建 V11，"
             "核对初始与最终列集哈希。移出对照固定 V11 换入列，换入对照固定 V11 移出列。"
             "这些对照借用了 V11 的交换数量和另一侧列集，不再独立判断是否允许交换。"
             "这是事后诊断，未计时。所有种子共用原测试集。", "",
             "表中为 V11 相对各对照的得分胜 / 平 / 负，绝对差不超过 10⁻¹² 计平。"
             "近似重复按整个列集检查，计数为与保留列或同批更小列号换入列的训练样本相关系数"
             "绝对值至少为 0.95 的换入列数。", ""]
    fields = ["v10", "vote_drop", "initial_drop", "initial_add"]
    table(lines, ["数据集", "输入数", "次数", "交换", "近似重复", "V10", "按原投票低分删",
                  "按初始条件低分删", "按初始条件高分补"], (
        [label, g.case_id.nunique(), len(g), g.swaps.sum(), g.duplicates.sum(),
         *(wtl(g.v11-g[field]) for field in fields)]
        for label, g in [("全部", data), *data.groupby("dataset")]))
    lines.extend(["[逐次得分](seed_audit.csv) · [完整种子复测](stability.md)", ""])
    data.to_csv(folder / "seed_audit.csv", index=False)
    (folder / "seed_audit.md").write_text("\n".join(lines), encoding="utf8")


def run(folder):
    arms = load_arms(folder / "paired.csv")
    old = read_original(ARCHIVE / "paired.csv")["v10"]
    gate = old.adaptive.eq(1) & old.budget.eq(0) & old.screened.gt(0)
    if not gate.equals(arms["v11"].attempted.eq(1)):
        raise ValueError("Attempt flags differ from the recorded V10 gate")
    steps = []
    with threadpool_limits(1):
        data = pd.DataFrame(replay(arms, steps))
    wanted = arms["v11"].index[arms["v11"].attempted.eq(1)]
    if data.case_id.duplicated().any() or set(data.case_id) != set(wanted):
        raise ValueError("Missing substitution audit")
    cost = pd.DataFrame(primary_cost(folder, arms))
    data.to_csv(folder/"audit.csv", index=False)
    pd.DataFrame(steps, columns=["case_id", "dataset", "step", "removed", "incoming", "gain", "cost",
                                 "fraction", "noise", "fee"]).to_csv(folder/"steps.csv", index=False)
    cost.to_csv(folder/"cost.csv", index=False)
    (folder/"audit.md").write_text(describe(data, steps, cost), encoding="utf8")
    print(f"Verified {len(data)} attempted cases, {len(steps)} exchanges.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--seeds", action="store_true", help="Repeat ablations after the stability study.")
    args = parser.parse_args()
    (seed_audit if args.seeds else run)(args.evidence)
