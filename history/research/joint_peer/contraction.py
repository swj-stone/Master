"""Exploratory deletion-only action for independently positive but redundant pairs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.joint_peer.benchmark import panels, registry
from research.joint_peer.report import EPS, load_arms, table, wtl
from research.joint_peer.selector import select_v14
from research.joint_peer.wide_test import DESIGNS, KEY, N_TRAIN, challenge, scores


def shorten(x, y, task, seed):
    trace = {}
    cols, info = select_v14(x, y, task=task, seed=seed, trace=trace)
    if not trace:
        return cols, cols
    independent = trace["matrix"].diagonal() > 0.
    joint = (trace["mask"] & (1 << np.arange(info["proposed"]))) != 0
    # The rule uses only the training objective, not simulated source IDs.
    dropped = trace["removed"][independent & ~joint]
    short = np.setdiff1d(cols, dropped, assume_unique=True)
    if len(short)!=len(cols)-len(dropped) or not len(short):
        raise ValueError("Invalid deletion-only selection")
    return cols, short


def real(arms, audit):
    for case, i, panel in registry.inputs(set(audit.index[audit.changed.eq(1)])):
        row = arms["v14"].loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired case {i}")
        cols, small = shorten(case.selection_X(), case.y, case.task, case.seed)
        if panels.bench.digest(cols)!=row.cols_sha:
            raise ValueError(f"Changed columns at {i}")
        value = float(case.score(*case.predict(small)))
        if not np.isfinite(value):
            raise ValueError(f"Invalid prediction at {i}")
        yield dict(case_id=i, dataset=row.dataset, task=row.task, metric=row.metric, k=row.k,
                   retained=len(small), removed=row.k-len(small), v14=row.score, short=value,
                   individual=audit.at[i,"independent"], full=arms["full"].at[i,"score"],
                   v8=arms["v8"].at[i,"score"])


def synthetic(prior):
    for seed, bg, design, x, train, y, task, order in challenge():
        key = (seed, bg, design, task)
        ref = prior.loc[key]
        cols, small = shorten(train, y[:N_TRAIN], task, seed)
        result = scores(x, y, {"v14": cols, "short": small}, task)
        if abs(result["score_v14"]-ref.score_v14)>EPS:
            raise ValueError(f"Changed support or score at {key}")
        removed = np.setdiff1d(cols, small)
        yield dict(zip(KEY,key), k=len(cols), retained=len(small), removed=len(removed),
                   noise=int((order[removed]>=14).sum()), v14=ref.score_v14,
                   individual=ref.score_independent, short=result["score_short"])


def run(folder):
    arms = load_arms(folder/"paired.csv")
    audit = pd.read_csv(folder/"audit.csv", keep_default_na=False).set_index("case_id")
    prior = pd.read_csv(folder/"wide_test.csv", keep_default_na=False).set_index(KEY)
    with threadpool_limits(1):
        real_data = pd.DataFrame(real(arms, audit)).sort_values("case_id")
        syn = pd.DataFrame(synthetic(prior))
    if (len(syn)!=128 or syn.duplicated(KEY).any() or
            list(real_data.case_id)!=list(audit.index[audit.changed.eq(1)])):
        raise ValueError("Incomplete deletion diagnostic")
    # With equal joint and independent decisions, no incumbent can be dropped.
    v = arms["v14"]
    changed = real_data[real_data.removed.gt(0)]
    base = arms["full"]
    updated = v.score.copy()
    updated.loc[real_data.case_id] = real_data.short.to_numpy()
    before = (v.k.lt(v.p) & (base.score-v.score).le(.02+EPS)).sum()
    after = (v.k.lt(v.p) & (base.score-updated).le(.02+EPS)).sum()
    lines = ["# 拒绝重复换入后是否还要移除旧列", "",
             "事后消融。若某对单独判断会接受，但联合判断拒绝，试着只移出对应旧列。"
             "选择过程只读训练数据，不读取生成器的来源标记。原 V14 保持固定宽度，"
             "此处允许列数减少。仅对受影响的正式配置重训，其他沿用相同列集的原有得分。"
             "未计时，不计入正式达标排名。", "",
             f"在 426 组中，{len(changed)} 组缩短，共少用 {changed.removed.sum()} 列。"
             f"相对 V14 的得分胜 / 平 / 负为 {wtl(updated-v.score)}，"
             f"删列且得分下降至多 0.02 的组数从 {before} 变为 {after}。", ""]
    table(lines, ["编号","名称","指标","原宽","新宽","V8","V14","逐对","只删","只删减 V14"], (
        [r.case_id,r.dataset,r.metric,r.k,r.retained,
         *(f"{s:.6f}" for s in (r.v8,r.v14,r.individual,r.short)),f"{r.short-r.v14:+.6f}"]
        for r in changed.itertuples()))
    lines.extend(["## 4,096 列的重复测量配置", "",
                  "沿用原始岭惩罚。移出后才查询背景噪声标记。下表每行按 32 组取均值或计数。", ""])
    table(lines, ["类型","指标","删掉噪声 / 删列","只删","V14","逐对","只删对 V14 胜 / 平 / 负",
                  "只删对逐对胜 / 平 / 负"], (
        [DESIGNS[design],"R²" if task=="regression" else "平衡准确率",f"{g.noise.sum()} / {g.removed.sum()}",
         *(f"{g[k].mean():.6f}" for k in ("short","v14","individual")),
         wtl(g.short-g.v14),wtl(g.short-g.individual)]
        for (design,task),g in syn.groupby(["design","task"])))
    lines.extend(["[原始配置](contraction.csv) · [生成配置](contraction_wide.csv)", ""])
    real_data.to_csv(folder/"contraction.csv", index=False)
    syn.to_csv(folder/"contraction_wide.csv", index=False)
    (folder/"contraction.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Checked {len(real_data)} affected cases and {len(syn)} synthetic cases.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
