"""Audit and compare a paired V14 run against every prior control."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.press_peer import report as previous
from research.press_peer.report import (
    BY_DATA, CLOCKS, EPS, META, TOLERANCES, compare_support, eligible, paired,
    table, time_ratio, wtl,
)


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"v14": "Single-peer V14", **previous.METHODS}
COUNTS = ("proposed", "accepted", "expanded", "pruned", "n_validation", "base_swaps")
PRIMARY = ("v8", "v13", "v12", "unadjusted")
WIDE, LARGE = "all/p>2048", "all/n_train>=5000"
SECTORS = {**previous.SECTORS, "classification": "分类", "regression": "回归",
           "changed-v8": "与 V8 列集不同", "same-v8": "与 V8 列集相同"}
KEYS = META + ["n_train", "n_test", "train_sha", "target_sha", "test_sha", "truth_sha"]


def load_arms(path):
    """Verify the archived supports and predictions without importing their clocks."""
    old = previous.load_arms(ROOT / "press_peer/evidence/paired.csv")
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {a: g.set_index("case_id").sort_index() for a, g in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one observation per method and configuration")
    if not (np.isfinite(data.score) & data.k.between(1, data.p) & data.k.mod(1).eq(0)).all():
        raise ValueError("Invalid score or selected width")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid clocks")
    v, full = arms["v14"], arms["full"]
    outputs = ["score", "pred_sha", "decision_sha"]
    fixed = ["k", "cols_sha", *outputs]
    for name, a in arms.items():
        if not a[KEYS].equals(old["v8"][KEYS]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name in old and not a[fixed].equals(old[name][fixed]):
            raise ValueError(f"Changed selections or predictions for {name}")
        if name not in ("full", "marginal_own") and not a.k.equals(v.k):
            raise ValueError(f"Width mismatch for {name}")
        same = a.cols_sha.eq(v.cols_sha)
        if not a.loc[same, outputs].equals(v.loc[same, outputs]):
            raise ValueError(f"Identical supports with different results for {name} and V14")
        a["select_ms"] = (a.select_ms1 + a.select_ms2) / 2
        a["total_ms"] = (a.total_ms1 + a.total_ms2) / 2
        a["joint"] = eligible(a, full) & time_ratio(a, full).lt(1)
    for field in COUNTS:
        x = pd.to_numeric(v[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V14 counter {field}")
        v[field] = x.astype(int)
    base = pd.read_csv(ROOT / "crossfit_peer/evidence/paired.csv", usecols=["case_id", "arm", "accepted"])
    swaps = base[base.arm.eq("v8")].set_index("case_id").accepted
    validated = (v.n_train - 384).clip(upper=384).where(v.proposed.gt(0), 0)
    expansion_ok = v.base_swaps.eq(0) & v.n_train.ge(448) & v.p.gt(32)
    if not (v.base_swaps.eq(swaps) & v.expanded.le(1) & v.proposed.le(8)
            & (v.expanded.eq(0) | expansion_ok)
            & v.proposed.le(np.minimum(v.k, v.p-v.k)) & v.accepted.le(v.proposed)
            & v.proposed.le(8*v.expanded) & v.pruned.le(2**v.proposed-1)
            & v.n_validation.eq(validated) & v.accepted.gt(0).eq(v.cols_sha.ne(arms["v8"].cols_sha))).all():
        raise ValueError("Inconsistent V14 proposals or support changes relative to V8")
    return {a: arms[a] for a in METHODS}


def groups(arms):
    v = arms["v14"]
    yield from previous.groups(arms["full"])
    reg = v.task.eq("regression")
    changed = v.cols_sha.ne(arms["v8"].cols_sha)
    for key, mask in (("classification", ~reg), ("regression", reg),
                      ("changed-v8", changed), ("same-v8", ~changed)):
        if mask.any():
            yield key, v.index[mask]


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in groups(arms):
        # Per-dataset results are computed separately, with metrics kept distinct.
        if "/dataset/" in scope:
            continue
        v, full = arms["v14"].loc[ids], arms["full"].loc[ids]
        for name, rows in arms.items():
            a = rows.loc[ids]
            ratio, ok = time_ratio(a, full), eligible(a, full)
            saved = (full.score - a.score)[a.k.lt(a.p) & ratio.lt(1)]
            counters = {key: a[key].sum() for key in COUNTS} if name == "v14" else {}
            methods.append(dict(scope=scope, method=name, comparator="full",
                                sum_select_ms=a.select_ms.sum(), sum_total_ms=a.total_ms.sum(),
                                reduced_score_ok=ok.sum(), balanced=a.joint.groupby(a.dataset).mean().mean(),
                                **counters, **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_loss_{t}": saved.le(t+EPS).sum() for t in TOLERANCES},
                                **{f"joint_save_{p}": (ok & ratio.lt(1-p/100)).sum() for p in (5, 10, 20)},
                                **paired(a, full, full)))
            if name != "v14":
                pairs.append(dict(scope=scope, method="v14", comparator=name,
                                  **compare_support(v, a), **paired(v, a, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    v = arms["v14"]
    out = dict(v[META + ["n_train", "n_test"]].items())
    for name, a in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name == "v14" else ()):
            out[f"{col}_{name}"] = a[col]
        if name != "v14":
            suffix = f"v14_vs_{name}"
            out[f"changed_{suffix}"] = v.cols_sha.ne(a.cols_sha)
            out[f"score_delta_{suffix}"] = v.score - a.score
            out[f"selection_ratio_{suffix}"] = v.select_ms / a.select_ms.replace(0, np.nan)
            out[f"time_ratio_{suffix}"] = v.total_ms / a.total_ms
            out[f"faster_{suffix}"] = time_ratio(v, a).lt(1)
            out[f"slower_{suffix}"] = time_ratio(a, v).lt(1)
    out["route"] = np.select([v.accepted.gt(0), v.proposed.gt(0), v.expanded.gt(0)],
                              ["实际换列", "有提案未换列", "搜索无提案"], default="未扩展")
    return pd.DataFrame(out)


def details(delta, by_metric=False):
    if by_metric:
        delta = delta.assign(metric=delta.metric.replace({"r2": "R2", "balanced_accuracy": "BA"}))
    keys = ["metric"] if by_metric else BY_DATA
    for key, g in delta.groupby(keys):
        if not isinstance(key, tuple):
            key = (key,)
        counters = {k: g[k+"_v14"].sum() for k in COUNTS}
        for name in previous.METHODS:
            d = g["score_delta_v14_vs_"+name]
            yield dict(zip(keys, key), comparator=name, n=len(g), **counters,
                       changed=g["changed_v14_vs_"+name].sum(),
                       v14_k=g.k_v14.mean(), other_k=g["k_"+name].mean(),
                       v14_score=g.score_v14.mean(), other_score=g["score_"+name].mean(),
                       score_delta=d.mean(), median_delta=d.median(),
                       wins=d.gt(EPS).sum(), ties=d.abs().le(EPS).sum(), losses=d.lt(-EPS).sum(),
                       v14_joint=g.joint_v14.sum(), other_joint=g["joint_"+name].sum(),
                       faster=g["faster_v14_vs_"+name].sum(), slower=g["slower_v14_vs_"+name].sum(),
                       v14_select_ms=g.select_ms_v14.sum(), other_select_ms=g["select_ms_"+name].sum(),
                       v14_total_ms=g.total_ms_v14.sum(), other_total_ms=g["total_ms_"+name].sum(),
                       median_time_ratio=g["time_ratio_v14_vs_"+name].median())


def rankings(arms):
    """Paired, name-weighted bootstrap. All methods share the same resampled names."""
    for scope, ids in groups(arms):
        if scope not in ("all", "extra", WIDE, LARGE, "classification", "regression"):
            continue
        full = arms["full"].loc[ids]
        n = full.dataset.nunique()
        weights = np.random.default_rng(867932).multinomial(n, np.full(n, 1/n), size=10000)
        others = {k: a.loc[ids] for k, a in arms.items() if k != "full"}
        for saving in (0, .10):
            hits = pd.DataFrame({k: eligible(a, full) & time_ratio(a, full).lt(1-saving)
                                 for k, a in others.items()})
            by_name = hits.groupby(full.dataset, sort=True).mean()
            diff = by_name.rsub(by_name.v14, axis=0)
            bootstrap = np.einsum("ij,jk->ik", weights, diff.to_numpy()) / n
            low, high = np.quantile(bootstrap, [.025, .975], axis=0)
            remaining = by_name.sum() - by_name
            tied = remaining.ge(remaining.max(axis=1) - EPS, axis=0)
            for j, name in enumerate(hits):
                yield dict(scope=scope, minimum_saving=saving, method=name, cases=len(ids),
                           datasets=n, joint=int(hits[name].sum()), balanced=by_name[name].mean(),
                           v14_minus_other=diff[name].mean(), low=low[j], high=high[j],
                           best_after_omitting_one=int(tied[name].sum()))


def ranking_text(ranks):
    lines = ["# 达标率对计权和省时要求的敏感性", "",
             "按配置达标数排序，同数时按名称等权达标率排序。名称等权先求每个数据集名称下的达标比例，"
             "再对名称取平均。每次去掉一个名称及其所有配置，最后一列统计其余名称等权时排名第一的次数，含并列。", "",
             "括号内为按名称配对重抽样 10,000 次的差值第 2.5 和 97.5 百分位。不同名称可能源自相同数据。"
             "区间只反映数据构成变化，未涵盖计时波动和多方法比较的影响。", ""]
    for (scope, saving), g in ranks.groupby(["scope", "minimum_saving"], sort=False):
        lines.extend([f"## {SECTORS[scope]}，两轮均省时超过 {saving:.0%}", ""])
        n, d = g.cases.iloc[0], g.datasets.iloc[0]
        order = g.sort_values(["joint", "balanced"], ascending=False)
        table(lines, ["方法", f"达标 / {n}", "名称等权", "等权 V14 减该方法（百分点）", f"去一后最高 / {d}"], (
            [METHODS[r.method], r.joint, f"{r.balanced:.1%}",
             "—" if r.method == "v14" else f"{100*r.v14_minus_other:+.2f} ({100*r.low:+.2f}, {100*r.high:+.2f})",
             r.best_after_omitting_one] for r in order.itertuples()))
    return "\n".join([*lines, "[排序数据](ranking.csv)", ""])


def activity(delta):
    for scope, part in previous.subsets(delta):
        for route, g in part.groupby("route"):
            count = (2**g.proposed_v14 - 1).sum()
            yield [SECTORS[scope], route, len(g), g.proposed_v14.sum(), g.accepted_v14.sum(),
                   f"{g.pruned_v14.sum()} / {count}" if count else "—",
                   wtl(g.score_delta_v14_vs_v8), wtl(g.score_delta_v14_vs_v13),
                   g.joint_v14.sum(), g.joint_v8.sum(),
                   f"{(g.select_ms_v14-g.select_ms_v8).sum():+.3f}",
                   f"{(g.total_ms_v14-g.total_ms_v8).sum():+.3f}"]


def markdown(methods, pairs, delta, metrics):
    lines = ["# Single-peer V14 配对实验", "",
             "主实验 405 组，补充实验 21 组。部分配置共用训练和测试样本。V6 指未校正版。"
             "V1、V4、V6 到 V14 逐组核对列数一致。同宽边际、F 和随机直接使用 V4 的列数。"
             "随机每组抽一次，计时固定该子集。自主边际按自己的规则选宽。", "",
             "每轮预热后计时三次，第二轮反转顺序。总耗时含选列、取列、预处理、训练和预测。"
             "每轮取中位数，再取两轮均值。保留比例、毫秒数和配对耗时比均取配置中位数。合计按每组执行一次求和。", "",
             "达标要求实际删列、得分相对全特征下降至多 0.02 个指标单位、两轮均快于全特征。"
             "各方法耗时比的分母为全特征总耗时。名称等权先按名称求平均再跨名称平均。"
             "高维和大样本等范围存在重叠。得分差绝对值至多 10⁻¹² 计平。", "",
             "[计权和重抽样](ranking.md) · [逐数据集对照](datasets.csv) · [各指标对照](metrics.csv)", ""]
    for scope, title in SECTORS.items():
        rows = methods[methods.scope.eq(scope)]
        if rows.empty:
            continue
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "选列合计 s", "总计 s", "耗时比",
                      "删列且保分", "达标", "名称等权", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok, r.joint_full, f"{r.balanced:.1%}", r.joint_save_10]
            for r in rows.itertuples()))

    lines.extend(["## V14 相对其他方法的变化", "",
                  "时间比以 V14 为分子。更快或更慢均需两轮一致。仅一方达标仍以全特征为参照。", ""])
    table(lines, ["范围", "对照", "同列数", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "分高且更快", "选列比", "总耗时比", "仅 V14 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.comparator], r.same_k, r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope == "all" or (r.scope in SECTORS and r.comparator in PRIMARY)))
    lines.extend(["## 扩展搜索、剪枝与实际换列", "",
                  "提案和接受按相对 V8 的换列对数累计。每组 q 对提案对应 2^q − 1 个非空组合。"
                  "剪枝列统计上界排除的组合数，未扩展的配置不计入分母。最后两列为 V14 减 V8 的逐配置时间差之和。"
                  "与 V8 列集相同的配置已核对预测和得分，达标差异只来自计时。", ""])
    table(lines, ["范围", "路径", "组数", "提案", "接受", "剪枝 / 非空组合", "对 V8 胜 / 平 / 负",
                  "对 V13 胜 / 平 / 负", "V14 达标", "V8 达标", "选列差 ms", "总耗时差 ms"], activity(delta))

    lines.extend(["## 相对 V8 改变列集的配置", "",
                  "按配置编号列出。得分差为 V14 减对照。耗时为两轮均值，单位为毫秒。", ""])
    changed = delta[delta.changed_v14_vs_v8]
    if changed.empty:
        lines.extend(["全部配置最终列集与 V8 相同。", ""])
    else:
        table(lines, ["编号", "数据集", "指标", "K", "提案", "接受", "V14", "对 V8 差", "对 V13 差",
                      "V14 总耗时", "V8 总耗时", "V13 总耗时", "V14 / V8 / V13 达标"], (
            [i, r.dataset, r.metric, r.k_v14, r.proposed_v14, r.accepted_v14,
             f"{r.score_v14:.6f}", f"{r.score_delta_v14_vs_v8:+.6f}", f"{r.score_delta_v14_vs_v13:+.6f}",
             f"{r.total_ms_v14:.3f}", f"{r.total_ms_v8:.3f}", f"{r.total_ms_v13:.3f}",
             f"{int(r.joint_v14)} / {int(r.joint_v8)} / {int(r.joint_v13)}"] for i, r in changed.iterrows()))

    lines.extend(["## 各指标的精度与时间", "",
                  "合并 R2 与 r2、BA 与 balanced_accuracy 的写法。按个人、批次等分组计算的指标分别保留。"
                  "得分差为 V14 减对照，逐配置等权。[指标明细](metrics.csv)列出全部对照。", ""])
    table(lines, ["指标", "组数", "对照", "V14 胜 / 平 / 负", "平均差", "中位差", "V14 达标",
                  "对照达标", "V14 总计 s", "对照总计 s"], (
        [r.metric, r.n, METHODS[r.comparator], f"{r.wins} / {r.ties} / {r.losses}",
         f"{r.score_delta:+.5f}", f"{r.median_delta:+.5f}", r.v14_joint,
         r.other_joint if r.comparator != "full" else "—",
         f"{r.v14_total_ms/1000:.4f}", f"{r.other_total_ms/1000:.4f}"]
        for r in metrics.itertuples() if r.comparator in (*PRIMARY, "marginal_fixed", "full")))

    lines.extend(["## 改变得分损失上限", "", "各列为相对全特征的得分原值损失上限。仍需删列且两轮均更快。", ""])
    table(lines, ["方法", *(f"{t:g}" if np.isfinite(t) else "不限" for t in TOLERANCES)], (
        [METHODS[row.method], *(row[f"joint_loss_{t}"] for t in TOLERANCES)]
        for _, row in methods[methods.scope.eq("all") & methods.method.ne("full")].iterrows()))
    totals = methods.set_index(["scope", "method"])
    trimmed = ("all/without-isolet", "all/without-isolet/without-cornell_polarity")
    lines.extend(["## 分轮计时与大任务影响", "",
                  "前两列为每轮总计，后两列为移除指定数据集后的两轮平均总计，单位为秒。", ""])
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[r.method], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *(f"{totals.loc[(scope, r.method), 'sum_total_ms']/1000:.4f}" for scope in trimmed)]
        for r in methods[methods.scope.eq("all")].itertuples()))

    lines.extend(["## 各数据集结果", "",
                  "按来源、数据集和指标平均，得分差为 V14 减对照，含未换列的配置。胜平负和配对总耗时比以 V8 为对照。"
                  "[逐数据集明细](datasets.csv)列出全部方法的得分、配对胜平负、选列时间、总耗时和达标数。", ""])
    table(lines, ["来源", "数据集", "指标", "组数", "提案", "接受", "与 V8 列集不同", "V14", "全特征",
                  *(f"对 {METHODS[b]} 差" for b in PRIMARY), "胜 / 平 / 负", "总耗时比"], (
        [f"{panel}/{cohort}", name, metric, len(g), g.proposed_v14.sum(), g.accepted_v14.sum(),
         g.changed_v14_vs_v8.sum(), f"{g.score_v14.mean():.5f}", f"{g.score_full.mean():.5f}",
         *(f"{g['score_delta_v14_vs_'+b].mean():+.5f}" for b in PRIMARY),
         wtl(g.score_delta_v14_vs_v8), f"{g.time_ratio_v14_vs_v8.median():.3f}"]
        for (panel, cohort, name, metric), g in delta.groupby(BY_DATA)))
    lines.extend(["[逐组变化](changes.csv) · [方法与分组](methods.csv) · [配对差异](comparison.csv) · "
                  "[配对记录](paired.csv) · [计时明细](raw-timings.csv.gz) · [实验协议](protocol.json)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    metrics = pd.DataFrame(details(delta, by_metric=True))
    ranks = pd.DataFrame(rankings(arms))
    for name, frame in (("methods", methods), ("comparison", pairs), ("ranking", ranks),
                        ("metrics", metrics), ("datasets", pd.DataFrame(details(delta)))):
        frame.to_csv(folder / f"{name}.csv", index=False)
    delta.to_csv(folder / "changes.csv")
    (folder / "summary.md").write_text(markdown(methods, pairs, delta, metrics), encoding="utf8")
    (folder / "ranking.md").write_text(ranking_text(ranks), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
