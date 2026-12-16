"""Compare V7 to the unadjusted V6 rule and the parallel V4-width controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.adaptive_peer.report import META, compare_support
from research.bounded_peer.report import paired
from research.fused_peer.report import groups
from research.peer_validation.report import EPS, time_ratio
from research.residual_peer.report import CLOCKS, RANGES, SECTORS
from research.selective_peer.report import PANELS, eligible, table


METHODS = {
    "v7": "Single-peer V7", "unadjusted": "V6 未校正", "v4": "Single-peer V4", "v6": "V6 校正",
    "v1": "Single-peer V1", "marginal_fixed": "同宽边际", "marginal_own": "自主边际",
    "F_v3": "同宽 F", "random_v3": "同宽随机选列", "full": "全特征",
}
COUNTS = ("activated", "budget", "exchanged", "anchors", "updates")
CONTROLS = ("unadjusted", "v4", "marginal_fixed", "random_v3")
PAIRS = [(a, b) for a in ("v7", "unadjusted") for b in METHODS if b != a]


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one observation per configuration and method")
    ref, full, v7 = arms["v4"], arms["full"], arms["v7"]
    if ref.panel.value_counts().to_dict() != PANELS or set(ref.index) != set(range(sum(PANELS.values()))):
        raise ValueError("Expected the 405 original, 12 transfer and nine holdout cases")
    if not data.k.between(1, data.p).all() or not full.k.equals(ref.p):
        raise ValueError("Invalid selected width")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(data.score) & np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Nonfinite scores or invalid times")
    identity = META + ["n_train", "n_test", "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[identity].equals(ref[identity]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name not in ("v1", "marginal_own", "full") and not rows.k.equals(ref.k):
            raise ValueError(f"Wrong matched width for {name}")
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["joint"] = eligible(rows, full) & time_ratio(rows, full).lt(1)

    for field in COUNTS:
        x = pd.to_numeric(v7[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V7 {field}")
        v7[field] = x.astype(int)
    limit = np.minimum(np.minimum(v7.k // 2, v7.p - v7.k), 8)
    if not (v7.activated.isin([0, 1]) & v7.exchanged.le(v7.budget)
            & v7.budget.eq(v7.activated * limit) & v7.activated.eq(v7.updates.gt(0))
            & v7.anchors.between(v7.activated, v7.updates) & v7.exchanged.le(v7.updates)
            & v7.updates.le(np.minimum(v7.k - 1, 8))
            & v7.exchanged.gt(0).eq(v7.cols_sha.ne(ref.cols_sha))).all():
        raise ValueError("Inconsistent V7 exchange counts relative to V4")
    exact = ["score", "pred_sha", "decision_sha"]
    for name, rows in arms.items():
        same = v7.cols_sha.eq(rows.cols_sha)
        if not v7.loc[same, exact].equals(rows.loc[same, exact]):
            raise ValueError(f"V7 and {name} disagree on identical supports")
    return {name: arms[name] for name in METHODS}


def summarize(arms, subsets=None):
    methods, pairs = [], []
    for scope, ids in (groups(arms["full"]) if subsets is None else subsets):
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            counts = {key: int(a[key].sum()) for key in COUNTS} if name == "v7" else {}
            methods.append(dict(scope=scope, method=name, comparator="full", sum_select_ms=a.select_ms.sum(),
                                sum_total_ms=a.total_ms.sum(), reduced_score_ok=int(ok.sum()), **counts,
                                mean_total_ms=a.total_ms.mean(), p95_total_ms=a.total_ms.quantile(.95),
                                **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_save_{p}": int((ok & ratio.lt(1-p/100)).sum()) for p in (5, 10, 20)},
                                **paired(a, full, full)))
        for name, other in PAIRS:
            a, b = rows[name], rows[other]
            pairs.append(dict(scope=scope, method=name, comparator=other,
                              **compare_support(a, b), **paired(a, b, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    out = dict(arms["full"][META].items())
    for name, rows in arms.items():
        keys = ("k", "score", "joint", "select_ms", "total_ms")
        for col in keys + (COUNTS if name == "v7" else ()):
            out[f"{col}_{name}"] = rows[col]
    for name, other in PAIRS:
        a, b = arms[name], arms[other]
        label = f"{name}_vs_{other}"
        out[f"changed_{label}"] = a.cols_sha.ne(b.cols_sha)
        out[f"score_delta_{label}"] = a.score - b.score
        out[f"selection_ratio_{label}"] = a.select_ms / b.select_ms.replace(0, np.nan)
        out[f"time_ratio_{label}"] = a.total_ms / b.total_ms
        out[f"faster_{label}"] = time_ratio(a, b).lt(1)
        out[f"slower_{label}"] = time_ratio(b, a).lt(1)
    return pd.DataFrame(out)


def dataset_changes(delta):
    for (panel, cohort, name, metric), g in delta.groupby(["panel", "cohort", "dataset", "metric"]):
        d = g.score_delta_v7_vs_unadjusted
        yield [f"{panel}/{cohort}", name, metric, f"{g.changed_v7_vs_unadjusted.sum()} / {len(g)}",
               f"{(d > EPS).sum()} / {(d.abs() <= EPS).sum()} / {(d < -EPS).sum()}",
               f"{g.score_v7.mean():.5f}", f"{g.score_unadjusted.mean():.5f}", f"{d.mean():+.5f}",
               f"{g.score_v4.mean():.5f}", f"{g.score_marginal_fixed.mean():.5f}",
               f"{g.score_random_v3.mean():.5f}", f"{g.score_full.mean():.5f}",
               f"{g.time_ratio_v7_vs_unadjusted.median():.3f}"]


def effects(delta):
    """Separate changed subsets from crossings caused only by measured runtime."""
    for name in ("unadjusted", "v4"):
        b = delta["joint_" + name]
        for label, subset in (("列集不同", True), ("列集相同", False)):
            mask = delta["changed_v7_vs_" + name].eq(subset)
            yield [METHODS[name], label, mask.sum(),
                   (mask & delta.joint_v7 & ~b).sum(), (mask & ~delta.joint_v7 & b).sum(),
                   f"{(delta.select_ms_v7 - delta['select_ms_' + name])[mask].sum():+.3f}",
                   f"{(delta.total_ms_v7 - delta['total_ms_' + name])[mask].sum():+.3f}"]


def activation_cost(delta):
    wide = delta.p.gt(32)
    active = delta.activated_v7.eq(1)
    changed = delta.exchanged_v7.gt(0)
    for label, mask in (("至多 32 列", ~wide), ("宽表未激活", wide & ~active),
                        ("激活未换列", active & ~changed), ("激活且换列", changed)):
        g = delta[mask]
        cost = g.select_ms_v7 - g.select_ms_v4
        delta_score = g.score_v7 - g.score_v4
        yield [label, len(g), int(g.updates_v7.sum()), f"{g.select_ms_v7.sum():.3f}",
               f"{g.select_ms_v4.sum():.3f}", f"{cost.sum():+.3f}", f"{cost.median():+.4f}",
               f"{(g.total_ms_v7 / g.total_ms_v4).median():.3f}",
               f"{(delta_score > EPS).sum()} / {(delta_score.abs() <= EPS).sum()} / {(delta_score < -EPS).sum()}"]


def markdown(methods, pairs, delta):
    lines = [
        "# Single-peer V7 配对实验", "",
        "主要对照为 V6 未校正，另用 V4 检查换列。V7、两版 V6 和 V4 各自计算保留列数，逐组核对一致。"
        "同宽边际、F 和随机选列直接取得 V4 的列数，耗时不含选宽。V1 和自主边际自行选宽。"
        "光谱回归和高维分组与主表有重叠。重复种子可能共用测试集，计数单位是配置。"
        "每个配置使用一个固定的随机子集，多次计时复用同一种子。", "",
        "总耗时包括选列、取列、预处理、拟合及预测。两个独立进程各预热一次、计时三次。"
        "每种方法先取进程内中位数，再取两轮平均值。保留比例、毫秒数和配对时间比按配置取中位数。"
        "时间比小于 1 表示前者更快。合计按每个配置执行一次求和。", "",
        "达标要求至少删一列、比全特征模型得分最多低 0.02 个指标单位、两轮都比全特征模型快。全留计失败。"
        "更快和更慢均要求两轮一致。得分差绝对值不超过 10⁻¹² 计平。0.02 用于描述变化幅度，没有进行显著性检验。", "",
    ]
    totals = methods.set_index(["scope", "method"])
    direct = pairs.set_index(["scope", "method", "comparator"])
    for scope, title in SECTORS.items():
        rows = methods.loc[methods.scope.eq(scope)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "选列合计 s", "总计 s", "总耗时 / 全特征",
                      "删列且保分", "达标", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok, r.joint_full, r.joint_save_10]
            for r in rows.itertuples()))

    lines.extend(["## 得分与速度的配对比较", "",
                  "每次比较使用同一组数据。胜平负和增降以本行前者为准，时间比以前者为分子。"
                  "仅前者与仅后者达标均按各自对全特征的判据统计。", ""])
    table(lines, ["方法", "对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "得分提高且更快", "选列比", "总耗时比", "仅前者 / 仅后者达标"], (
        [METHODS[r.method], METHODS[r.comparator], r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster,
         f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.loc[pairs.scope.eq("all")].itertuples()))

    lines.extend(["## 换列效果", "",
                  "换列组数、换列胜平负及幅度只统计 V7 与该行对照选出的列集不同的配置。"
                  "时间比覆盖该范围全部配置。未换列增量是列集相同的配置中 V7 相对对照增加的选列时间合计。", ""])
    table(lines, ["范围", "对照", "换列 / 总组数", "换列胜 / 平 / 负", "换列增 / 降至少 0.02",
                  "选列比", "总耗时比", "未换列增量 ms"], (
        [title, METHODS[other], f"{r.changed} / {r.n}",
         f"{r.changed_wins} / {r.changed_ties} / {r.changed_losses}", f"{r.changed_up_002} / {r.changed_down_002}",
         f"{r.median_selection_ratio:.3f}", f"{r.median_time_ratio:.3f}", f"{r.unchanged_select_cost_ms:+.3f}"]
        for scope, title in RANGES.items() for other in CONTROLS
        for r in direct.loc[[(scope, "v7", other)]].itertuples()))

    lines.extend(["## 换列与计时对达标数的影响", "",
                  "列集相同时得分相同，达标差异完全来自计时。时间差为 V7 减对照的合计值。", ""])
    table(lines, ["对照", "列集", "组数", "仅 V7 达标", "仅对照达标", "选列差 ms", "总耗时差 ms"], effects(delta))

    lines.extend(["## V7 的代表列与更新次数", "",
                  "算法内换列以 V4 初选集合为参照。代表列是参与条件更新的原始入选列。"
                  "更新次数还包括参与后续计算的新换入列。代表列、更新次数、换列预算和实际换入列数均为合计。", ""])
    table(lines, ["范围", "组数", "激活组数", "代表列", "更新次数", "预算", "换入列", "换列组数", "达标"], (
        [title, int(t.n), int(t.activated), int(t.anchors), int(t.updates), int(t.budget),
         int(t.exchanged), int(direct.loc[(scope, "v7", "v4"), "changed"]), int(t.joint_full)]
        for scope, title in RANGES.items() for t in [totals.loc[(scope, "v7")]]))
    lines.extend(["## 激活后的实际开销", "",
                  "相对 V4，选列时间差包括探测和重排的额外计算，也受计时波动影响。"
                  "宽表未激活包括不满足计算条件的配置。总耗时比取各配置比值的中位数。", ""])
    table(lines, ["执行路径", "组数", "更新次数", "V7 选列合计 ms", "V4 选列合计 ms",
                  "选列差合计 ms", "选列差中位数 ms", "总耗时比", "得分胜 / 平 / 负"], activation_cost(delta))

    lines.extend(["## 主实验各指标的得分损失", "", "按配置计算全特征得分减去选列得分，再分别取中位数。负值表示改善。", ""])
    labels = [m for m in METHODS if m != "full"]
    table(lines, ["指标", "组数", *[METHODS[m] for m in labels]], (
        [metric, len(g), *[f"{(g.score_full - g['score_'+m]).median():+.5f}" for m in labels]]
        for metric, g in delta.loc[delta.panel.eq("main")].groupby("metric")))

    diff = delta.score_delta_v7_vs_unadjusted
    large = delta.loc[diff.abs().ge(.02-EPS)].sort_values("score_delta_v7_vs_unadjusted")
    lines.extend(["## V7 相对 V6 未校正的较大得分变化", "",
                  f"绝对得分差至少为 0.02 的配置共 {len(large)} 组。得分差取 V7 减 V6 未校正。", ""])
    if len(large):
        table(lines, ["编号", "数据集", "种子", "指标", "K / p", "V7", "V6 未校正", "得分差", "V4", "全特征", "总耗时比"], (
            [r.Index, r.dataset, r.seed, r.metric, f"{r.k_v7} / {r.p}", f"{r.score_v7:.5f}",
             f"{r.score_unadjusted:.5f}", f"{r.score_delta_v7_vs_unadjusted:+.5f}", f"{r.score_v4:.5f}",
             f"{r.score_full:.5f}", f"{r.time_ratio_v7_vs_unadjusted:.3f}"] for r in large.itertuples()))

    lines.extend(["## 不同配置的运行时间分布", "", "以下按每个配置两轮中位数的均值统计，单位为毫秒。", ""])
    table(lines, ["方法", "中位数", "平均数", "第 95 百分位", "最大值"], (
        [METHODS[r.method], f"{r.median_total_ms:.3f}", f"{r.mean_total_ms:.3f}",
         f"{r.p95_total_ms:.3f}", f"{delta['total_ms_'+r.method].max():.3f}"]
        for r in methods.loc[methods.scope.eq("all")].itertuples()))
    lines.extend(["## 两轮总耗时与大任务影响", "", "单位为秒。前两列时间为两轮各自的全部配置合计，后两列为排除指定数据集后的两轮平均合计。", ""])
    trimmed = ["all/without-isolet", "all/without-isolet/without-cornell_polarity"]
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[name], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *[f"{totals.loc[(scope, name), 'sum_total_ms']/1000:.4f}" for scope in trimmed]]
        for name in METHODS for r in [totals.loc[("all", name)]]))
    lines.extend(["## 各数据集结果", "",
                  "按来源、数据集和指标分别取配置的平均得分。换列、胜平负、得分差和总耗时比均比较 V7 与 V6 未校正。", ""])
    table(lines, ["来源", "数据集", "指标", "换列 / 总组数", "胜 / 平 / 负", "V7", "V6 未校正", "得分差",
                  "V4", "同宽边际", "同宽随机", "全特征", "总耗时比"], dataset_changes(delta))
    lines.extend(["[逐配置变化](changes.csv) · [各方法及数据集](methods.csv) · [配对差异](comparison.csv) · [配对原始记录](paired.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    summary = markdown(methods, pairs, delta)
    methods.to_csv(folder / "methods.csv", index=False)
    pairs.to_csv(folder / "comparison.csv", index=False)
    delta.to_csv(folder / "changes.csv")
    (folder / "summary.md").write_text(summary, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
