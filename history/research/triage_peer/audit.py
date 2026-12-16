"""Replay every decision and separate the width, replacement and screening effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.triage_peer.benchmark import panels, registry
from research.triage_peer.report import EPS, load_arms, table, wtl
from research.triage_peer.selector import COUNTERS, select_v15
from research.triage_peer.verify import exhaustive

VARIANTS = {
    "fixed": dict(fixed=True), "ungated": dict(gate=False),
    "no_price": dict(price=0.), "half_price": dict(price=.125), "double_price": dict(price=.5),
    "small": dict(ridge=1), "medium": dict(ridge=2), "large": dict(ridge=3),
}
TITLES = {"v8": "V8", "v14": "V14", "fixed": "禁止缩宽", "ungated": "取消筛查",
          "truncated": "V8 截至相同列数", "no_price": "去掉耗时项", "half_price": "耗时权重减半",
          "double_price": "耗时权重加倍", "small": "固定 √m", "medium": "固定 m/4", "large": "固定 m"}


def check_plan(x, y, task, trace, cols, row):
    if not trace:
        if row.lambda_id or row.proposed or row.deleted:
            raise ValueError("Invalid fallback")
        return dict(masks=0, profiled=0, plans=0, possible=0, error=0., share=0.)
    if row.proposed:
        val = trace["validation"]
        if len(np.unique(val)) != row.n_validation or len(np.intersect1d(trace["rows"], val)):
            raise ValueError("Fitting and validation rows overlap")
    value, ref, rid, mask, tried = exhaustive(x, y, task, trace)
    err = abs(trace["risk"]-trace["credit"]-value)
    if not err <= 1.e-8 or mask != trace["mask"] or rid != row.lambda_id:
        raise ValueError(f"Objective mismatch at {row.name}, error {err}")
    np.testing.assert_array_equal(ref, cols, err_msg=f"Wrong optimal support at {row.name}")
    # The removed vote mass measures pure deletions only. Exchanges have separate credit.
    old = trace.get("removed", np.empty(0, dtype=int))
    swapped = old[(mask & (1 << np.arange(len(old)))) != 0]
    dropped = ~np.isin(trace["base"], np.r_[cols, swapped])
    x = trace["scores"][dropped]
    share = np.sum(x**2/(x+trace["noise"]))/trace["mass"]
    if (dropped.sum() != row.deleted or share > 1/np.sqrt(len(trace["rows"]))+EPS
            or row.deleted > len(trace["base"])//4 or not np.isin(trace["context"], cols).all()):
        raise ValueError(f"Invalid deletion at {row.name}")
    return dict(masks=1 << row.proposed, profiled=trace["profile_count"], plans=tried,
                possible=trace["eligible"], error=err, share=share)


def evaluate(arms):
    v = arms["v15"]
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        x = case.selection_X()
        kw = dict(task=case.task, seed=case.seed)
        trace = {}
        cols, info = select_v15(x, case.y, trace=trace, **kw)
        base = trace.get("base", cols)
        digest = panels.bench.digest
        if (digest(cols) != row.cols_sha or digest(base) != arms["v8"].at[i, "cols_sha"]
                or any(info[k] != row[k] for k in COUNTERS)):
            raise ValueError(f"Changed decision at {i}")
        checks = check_plan(x, case.y, case.task, trace, cols, row)
        alt, alt_err = cols, 0.
        if trace:
            val, alt, _, _, _ = exhaustive(x, case.y, case.task, trace, reassociate=True)
            alt_err = abs(val-trace["risk"]+trace["credit"])
            if not alt_err <= 1.e-8:
                raise ValueError(f"Unstable objective at {i}")
        controls = {name: select_v15(x, case.y, **kw, **opt)[0] for name, opt in VARIANTS.items()}
        restore = select_v15(x, case.y, **kw, fixed=True, gate=False)[0]
        if (digest(restore) != arms["v14"].at[i, "cols_sha"] or len(controls["fixed"]) != len(base)
                or (not row.screened and not np.array_equal(controls["ungated"], cols))):
            raise ValueError(f"Invalid ablation at {i}")
        # At K15, use only V8's original ordering. Ties keep the smaller column id.
        if row.deleted:
            order = np.lexsort((base, -trace["scores"]))
            controls["truncated"] = np.sort(base[order[:len(cols)]])
        else:
            controls["truncated"] = base
        result = dict(case_id=i, dataset=row.dataset, metric=row.metric, task=row.task,
                      p=row.p, k=row.k, n_train=row.n_train, v15=row.score,
                      full=arms["full"].at[i,"score"], **{k: info[k] for k in COUNTERS}, **checks)
        # Compute test scores only after all decisions are frozen. No timing here.
        cache = {a.at[i,"cols_sha"]: a.at[i,"score"] for a in arms.values()}
        alt_key = digest(alt)
        if alt_key not in cache:
            cache[alt_key] = float(case.score(*case.predict(alt)))
        if not np.isfinite(cache[alt_key]):
            raise ValueError(f"Invalid alternate score at {i}")
        result.update(alt_k=len(alt), alt_in=len(np.setdiff1d(alt, cols)), alt_err=alt_err,
                      alt_score=cache[alt_key], alt_changed=int(alt_key != row.cols_sha))
        for name in TITLES:
            if name in controls:
                choice = controls[name]
                key, size = digest(choice), len(choice)
                if key not in cache:
                    cache[key] = float(case.score(*case.predict(choice)))
            else:
                key, size = arms[name].at[i,"cols_sha"], arms[name].at[i,"k"]
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}, {name}")
            result.update({name: cache[key], "k_"+name: size, "diff_"+name: int(key != row.cols_sha)})
        yield result


def describe(d):
    active = d[d.lambda_id.gt(0)]
    changed = d[d.deleted.gt(0)]
    lines = ["# V15 逐组复算与消融", "",
             f"重放全部 {len(d)} 组。{len(active)} 组进入宽度目标，"
             f"其余 {len(d)-len(active)} 组沿用 V8。{d.proposed.gt(0).sum()} 组提出换列。"
             "有提案时，独立重拟合共同列及逐列扩展的局部岭模型，核对提案与复核使用的行互不重合。"
             "对每个换列组合和每个正则化系数，遍历所有满足预算的弱列前缀。"
             f"共复算 {d.plans.sum():,} 种决策，目标值最大绝对误差 {d.error.max():.3g}。"
             "单列权重按原生计算次序求值时，所有最优列集、掩码和系数均与原生结果一致。", "",
             f"含空集的换列组合共 {d.masks.sum():,} 个，其中非空 {d.masks.sum()-len(active):,} 个。"
             f"原生算法对 {d.profiled.sum():,} 个组合计算了最优列数，其余仅计算换列收益和下界。"
             "这一步没有省去提案生成。验证范围限于候选池和局部目标。", "",
             "禁止缩宽保留投影前筛查和换列，取消筛查仍可缩宽。同时禁用两项时，列集逐组复现 V14。"
             "V8 截断按原得分取前 K15 列，同分优先保留列号小的列。"
             "其余各项分别改变耗时权重或固定局部正则化系数。每次仅改表中所指的一项。"
             "预测器和数据划分固定，相同列集复用得分。以下统计只评估预测质量，不含计时。", ""]
    scopes = [("全部", d), ("缩宽", changed), ("实际换列", d[d.accepted.gt(0)]),
              ("投影前跳过", d[d.screened.gt(0)]), ("超过 2,048 列", d[d.p.gt(2048)]),
              ("至少 5,000 行", d[d.n_train.ge(5000)]),
              ("回归", d[d.task.eq("regression")]), ("分类", d[d.task.ne("regression")])]
    table(lines, ["范围", "对照", "组数", "列集不同", "V15 少选总列数", "V15 胜 / 平 / 负",
                  "升 / 降至少 0.02", "删列且保分 V15 / 对照"], (
        [label, title, len(g), g["diff_"+key].sum(), (g["k_"+key]-g.k).sum(), wtl(delta),
         f"{(delta>=.02-EPS).sum()} / {(delta<=-.02+EPS).sum()}",
         f"{(g.k.lt(g.p) & (g.full-g.v15).le(.02+EPS)).sum()} / "
         f"{(g['k_'+key].lt(g.p) & (g.full-g[key]).le(.02+EPS)).sum()}"]
        for label, g in scopes if len(g)
        for key, title in TITLES.items()
        if label in ("全部", "缩宽") or key in ("v8", "v14", "fixed", "ungated", "truncated", "no_price")
        for delta in [g.v15-g[key]]))
    lines.extend(["## 同一指标下缩宽的影响", "",
                  "下表限缩宽组，差值为 V15 减对照。只合并同一指标的不同拼写。", ""])
    metric = changed.metric.replace({"r2":"R2", "balanced_accuracy":"BA"})
    table(lines, ["指标", "组数", "少选列数均值", "删去的权重占比中位数", "对 V8 平均差",
                  "对禁止缩宽平均差", "对截断平均差", "对全特征平均差"], (
        [label, len(g), f"{g.deleted.mean():.2f}", f"{g.share.median():.2%}",
         *(f"{(g.v15-g[a]).mean():+.5f}" for a in ("v8","fixed","truncated","full"))]
        for label, g in changed.groupby(metric)))
    lines.extend(["## 边界列的浮点敏感性", "",
                  "正式实现按 s × (s / (s + b)) 计算权重，先算除法。另用 s² / (s + b) 穷举一次。"
                  f"共 {d.alt_changed.sum()} 组列集变化，替代目标最优值与正式目标值最大差 {d.alt_err.max():.3g}。"
                  "以下是发生变化的配置，列数相同时换入数等于换出数。替代顺序不参与正式计时或主结果。", ""])
    table(lines, ["编号","名称","指标","正式列数","替代列数","换入","正式得分","替代得分","替代减正式"], (
        [r.case_id, r.dataset, r.metric, r.k, r.alt_k, r.alt_in, f"{r.v15:.7f}", f"{r.alt_score:.7f}",
         f"{r.alt_score-r.v15:+.7f}"] for r in d.itertuples() if r.alt_changed))
    lines.extend(["## 改变列集的配置", "",
                  "下表收录 V15 与 V8 或 V14 列集不同的配置。系数编号 1、2、3 分别对应 √m、m/4、m。", ""])
    table(lines, ["编号","名称","指标","原列数","新列数","换入","系数","V8","V14","禁止缩宽",
                  "取消筛查","截断","V15","全特征","V15 减 V8"], (
        [r.case_id,r.dataset,r.metric,r.k_v8,r.k,r.accepted,r.lambda_id,
         *(f"{s:.6f}" for s in (r.v8,r.v14,r.fixed,r.ungated,r.truncated,r.v15,r.full)), f"{r.v15-r.v8:+.6f}"]
        for r in d.itertuples() if r.diff_v8 or r.diff_v14))
    return "\n".join([*lines, "[逐组记录](audit.csv)", ""])


def run(folder):
    arms = load_arms(folder/"paired.csv")
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate(arms)).sort_values("case_id")
    if list(data.case_id) != list(arms["v15"].index):
        raise ValueError("Incomplete audit")
    data.to_csv(folder/"audit.csv", index=False)
    (folder/"audit.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} configurations including {data.plans.sum()} feasible plans.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
