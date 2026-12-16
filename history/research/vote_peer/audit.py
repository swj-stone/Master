"""Untimed ablations. Reconstruct the exchange path by separate least-squares fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.guarded_peer.audit import repeated
from research.guarded_peer.sensitivity import primary_cost
from research.substitute_peer.selector import select_v11
from research.vote_peer.benchmark import panels, registry
from research.vote_peer.calibrate import GRID
from research.vote_peer.replay import reference
from research.vote_peer.report import COUNTS, EPS, load_arms, table, wtl
from research.vote_peer.selector import select_v12


ALTERNATIVES = {"vote": "原投票", "root_vote": "投票乘残差标准差", "weighted_vote": "投票乘残差方差",
                "cost": "局部删除代价", "strict": "拒绝所有近似重复", "unchecked": "跳过整集检查",
                "partial": "先移除共同方向（事后）"}


def replay(arms, steps):
    current = arms["v12"]
    for case, i, panel in registry.inputs(set(current.index[current.attempted.eq(1)])):
        row = current.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Different input at {i}")
        x, trace = case.selection_X(), {}
        kw = dict(task=case.task, seed=case.seed)
        native, info = select_v12(x, case.y, **kw)
        chosen, details = reference(x, case.y, trace=trace, **kw)
        base, z = trace["base"], trace["z"]
        v11 = select_v11(x, case.y, **kw)[0]
        if (not np.array_equal(chosen, native) or any(info[f] != row[f] for f in COUNTS)
                or any(info[f] != v for f, v in details.items())
                or any(panels.bench.digest(t) != arms[a].at[i, "cols_sha"]
                       for t, a in ((base, "v4"), (v11, "v11"), (chosen, "v12")))):
            raise ValueError(f"Independent refit differs at {i}")
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}

        def evaluate(cols):
            key = panels.bench.digest(cols)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(cols)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}")
            return cache[key]

        out = dict(case_id=i, dataset=row.dataset, metric=row.metric, p=row.p, k=row.k,
                   enabled=info["replaced"], checked=info["checked"], blocked=info["blocked"],
                   blocked_ids=" ".join(map(str, sorted(trace["rejected"]))),
                   changed=int(not np.array_equal(chosen, v11)), v4=evaluate(base))
        # Each prefix is fixed by the training sketch. Evaluation records
        # the intervening deletion and addition; it cannot feed back into search.
        active = base
        for pos, step in enumerate(trace["log"], 1):
            kept = np.setdiff1d(active, [step["removed"]])
            nxt = np.union1d(kept, [step["incoming"]])
            if len(kept) != row.k-1 or len(nxt) != row.k:
                raise ValueError(f"Invalid exchange prefix at {i}, {pos}")
            steps.append(dict(case_id=i, dataset=row.dataset, step=pos, **step,
                              before=evaluate(active), dropped=evaluate(kept), after=evaluate(nxt)))
            active = nxt
            if pos <= 2:
                out[f"cap{pos}"] = evaluate(active)
        if not np.array_equal(active, chosen):
            raise ValueError(f"Different final columns at {i}")
        for cap in (1, 2):
            out.setdefault(f"cap{cap}", evaluate(chosen))
        for name, cols in (("v11", v11), ("v12", chosen)):
            kept, added = np.intersect1d(base, cols), np.setdiff1d(cols, base)
            out[name] = evaluate(cols)
            out["swaps_"+name] = len(added)
            out["copies_"+name] = repeated(z, kept, added)
            out["after_drop_"+name] = evaluate(kept)
        if len(trace["log"]) != out["swaps_v12"]:
            raise ValueError(f"Exchange count differs at {i}")
        for name in ALTERNATIVES:
            if name in GRID:
                cols = select_v12(x, case.y, policy=GRID[name], **kw)[0]
            elif info["blocked"] or (name != "unchecked" and any(s["near"] for s in trace["log"])):
                cols = reference(x, case.y, strict=name == "strict", check_peers=name != "unchecked",
                                 partial=name == "partial", **kw)[0]
            else:
                cols = chosen
            if len(cols) != row.k:
                raise ValueError(f"Changed width at {i}")
            out[name] = evaluate(cols)
            out["different_"+name] = int(not np.array_equal(chosen, cols))
            out["exchanges_"+name] = len(np.setdiff1d(cols, base))
        yield out


def describe(data, steps):
    lines = ["# V12 换列复核", "",
             f"在 {len(data)} 组检测到共同方向且有外部候选的配置中，{data.enabled.sum()} 组建立了局部模型。"
             "保留训练抽样、投票排序和初选列，在增广矩阵上独立求解每个可删列对应的最小二乘问题。"
             "对最终候选逐一检查所有保留列，省略原生代码的相关系数界。"
             "复核两种实现的最终列集、检查次数、阻止次数和交换数量。逐步轨迹来自独立求解。", "",
             "下表按完整配置统计，未尝试的配置沿用原决定。不同删除规则重新选择换入列和交换次数，"
             "其他步骤固定。最后三项只改变全列集检查。未触发分歧的步骤复用相同列集。"
             "得分从同一列集的已核验结果中读取，遇到新列集重新训练。此处不计时，不改变主方法。", ""]
    table(lines, ["删除规则或检查方式", "与 V12 不同", "V12 胜 / 平 / 负", "升 / 降至少 0.02",
                  "对照换入数（仅尝试组）"], (
        [title, data["different_"+name].sum(),
         f"{(diff>EPS).sum()} / {426-(abs(diff)>EPS).sum()} / {(diff< -EPS).sum()}",
         f"{(diff>=.02-EPS).sum()} / {(diff<=-.02+EPS).sum()}", data["exchanges_"+name].sum()]
        for name, title in ALTERNATIVES.items() for diff in [data.v12-data[name]]))
    lines.extend(["## 换列和误删", "",
                  "以下仅看触发尝试的配置。近似重复按最终保留列或同批列号更小的换入列中任意一列与该换入列"
                  "绝对相关系数达到 0.95 计数。存在相关性不能单独证明该列无用。仅删除后的列数与最终模型不同。", ""])
    table(lines, ["方法", "交换组数", "换入列", "近似重复", "仅删除与初选相比降分超过 0.02",
                  "最终与初选相比胜 / 平 / 负"], (
        [name.upper(), data["swaps_"+name].gt(0).sum(), data["swaps_"+name].sum(),
         data["copies_"+name].sum(), (data.v4-data["after_drop_"+name]>.02+EPS).sum(),
         wtl(data[name]-data.v4)] for name in ("v11", "v12")))
    lines.extend(["## V12 与 V11 列集不同的配置", "",
                  "表内 V4 是换列前的得分，删除后和最终得分分别对应各自方法。", ""])
    table(lines, ["编号", "数据集", "K", "V4", "V11 删除后", "V11", "V12 删除后", "V12", "差值",
                  "V12 交换", "被拦截", "不检查时得分"], (
        [r.case_id, r.dataset, r.k, *(f"{v:.5f}" for v in
         (r.v4, r.after_drop_v11, r.v11, r.after_drop_v12, r.v12)), f"{r.v12-r.v11:+.5f}",
         r.swaps_v12, r.blocked, f"{r.unchecked:.5f}"] for r in data[data.changed.eq(1)].itertuples()))
    lines.extend(["## 逐步影响", "",
                  "若把同一条路径截断到至多一次或两次交换，V12 最终得分与该前缀相比的胜 / 平 / 负依次为 "
                  f"{wtl(data.v12-data.cap1)} 和 {wtl(data.v12-data.cap2)}。这里仅统计尝试组。"
                  "下表列出相对 V11 绝对变化达到 0.02 的配置中 V12 的每一次交换。"
                  "没有交换的配置见上表。训练增益按局部目标计，其他分数由测试集计算。"
                  "中间删除列的模型宽度为 K−1，交换前后为 K。所有列集均在读取测试得分前由训练数据确定。", ""])
    large = set(data.case_id[(data.v12-data.v11).abs().ge(.02-EPS)])
    table(lines, ["编号", "数据集", "步骤", "移出", "换入", "训练增益", "交换前", "仅删除", "交换后"], (
        [s["case_id"], s["dataset"], s["step"], s["removed"], s["incoming"],
         *(f"{s[f]:.5f}" for f in ("gain", "before", "dropped", "after"))]
        for s in steps if s["case_id"] in large))
    lines.extend(["[全部复算](audit.csv) · [交换轨迹](steps.csv) · [选列成本敏感性](cost.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    steps = []
    with threadpool_limits(1):
        data = pd.DataFrame(replay(arms, steps)).sort_values("case_id")
    wanted = arms["v12"].index[arms["v12"].attempted.eq(1)]
    if list(data.case_id) != list(wanted) or len(steps) != data.swaps_v12.sum():
        raise ValueError("Incorrect audit coverage")
    cost = pd.DataFrame(primary_cost(folder, arms))
    cost.to_csv(folder/"cost.csv", index=False)
    data.to_csv(folder/"audit.csv", index=False)
    pd.DataFrame(steps).to_csv(folder/"steps.csv", index=False)
    (folder/"audit.md").write_text(describe(data, steps), encoding="utf8")
    print(f"Verified {len(data)} candidate screens, {len(steps)} exchanges.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
