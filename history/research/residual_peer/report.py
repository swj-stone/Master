"""V6 fixed-width residual selection, paired comparisons and exchange audit."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.adaptive_peer.report import META, compare_support
from research.bounded_peer.report import paired
from research.fused_peer.report import BINS, SECTIONS, groups
from research.peer_validation.report import EPS, time_ratio
from research.selective_peer.report import PANELS, eligible, table


METHODS = {
    "v6": "Single-peer V6", "unadjusted": "V6 未校正", "v4": "Single-peer V4", "v5": "Single-peer V5",
    "v1": "Single-peer V1", "marginal_fixed": "同宽边际", "marginal_own": "自主边际",
    "F_v3": "同宽 F", "random_v3": "同宽随机选列", "full": "全特征",
}
COUNTS = ("activated", "budget", "exchanged")
RESIDUAL = ("v6", "unadjusted")
CONTROLS = ("v4", "unadjusted", "marginal_fixed", "random_v3")
PAIRS = [(name, other) for name in RESIDUAL for other in METHODS if other != name]
SECTORS = {**SECTIONS, "main/cohort/spectra": "光谱回归", "all/p>2048": "全部超过 2,048 列"}
RANGES = {**SECTORS, **{f"all/{label}": label for label in BINS[:-1]}}
CLOCKS = ("select_ms1", "select_ms2", "total_ms1", "total_ms2")


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one observation per configuration and method")
    ref, full, v6 = arms["v4"], arms["full"], arms["v6"]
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

    exact = ["score", "pred_sha", "decision_sha"]
    for name in RESIDUAL:
        a = arms[name]
        for field in COUNTS:
            x = pd.to_numeric(a[field], errors="raise")
            if not (x.ge(0) & x.mod(1).eq(0)).all():
                raise ValueError(f"Invalid {name} {field}")
            a[field] = x.astype(int)
        changed = a.cols_sha.ne(ref.cols_sha)
        if not (a.activated.isin([0, 1]) & a.activated.eq(a.budget.gt(0).astype(int))
                & a.budget.le(np.minimum(a.k // 2, a.p - a.k)) & a.exchanged.le(a.budget)
                & a.exchanged.le(np.minimum(a.k, a.p - a.k))
                & a.exchanged.gt(0).eq(changed) & (~changed | a.activated.eq(1))).all():
            raise ValueError(f"Inconsistent {name} exchange counts")
        if not a.loc[~changed, exact].equals(ref.loc[~changed, exact]):
            raise ValueError(f"Same V4/{name} support produced different predictions")
    other = arms["unadjusted"]
    fixed = ["activated", "budget"]
    if not v6[fixed].equals(other[fixed]) or v6.exchanged.gt(other.exchanged).any():
        raise ValueError("Unmatched activation or exchange budget")
    same = v6.cols_sha.eq(other.cols_sha)
    if not v6.loc[same, exact].equals(other.loc[same, exact]):
        raise ValueError("Same adjusted and unadjusted support produced different predictions")
    return {name: arms[name] for name in METHODS}


def summarize(arms, subsets=None):
    methods, pairs = [], []
    for scope, ids in (groups(arms["full"]) if subsets is None else subsets):
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            counts = {key: int(a[key].sum()) for key in COUNTS} if name in RESIDUAL else {}
            methods.append(dict(scope=scope, method=name, comparator="full", sum_select_ms=a.select_ms.sum(),
                                sum_total_ms=a.total_ms.sum(), reduced_score_ok=int(ok.sum()), **counts,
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
        for col in keys + (COUNTS if name in RESIDUAL else ()):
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
        if not (g.changed_v6_vs_v4 | g.changed_unadjusted_vs_v4).any() and cohort != "spectra":
            continue
        d = g.score_delta_v6_vs_v4
        yield [f"{panel}/{cohort}", name, metric, f"{g.changed_v6_vs_v4.sum()} / {len(g)}",
               f"{(d > EPS).sum()} / {(d.abs() <= EPS).sum()} / {(d < -EPS).sum()}",
               f"{g.score_v4.mean():.5f}", f"{g.score_unadjusted.mean():.5f}", f"{g.score_v6.mean():.5f}", f"{d.mean():+.5f}",
               f"{g.score_marginal_fixed.mean():.5f}", f"{g.score_random_v3.mean():.5f}",
               f"{g.score_full.mean():.5f}", f"{g.time_ratio_v6_vs_v4.median():.3f}"]


def markdown(methods, pairs, delta):
    lines = [
        "# Single-peer V6 配对实验", "",
        "V6 按候选数量校正。V6 未校正沿用同一激活条件和换列预算。两版 V6 与 V5 各自计算保留列数，与 V4 逐组相同。"
        "同宽边际、F 和随机选列直接取得 V4 的列数。"
        "V1 和自主边际自行选宽。光谱回归和高维分组与主表有重叠。重复种子可能共用测试集，计数单位是配置。", "",
        "总耗时涵盖选列、取列、预处理、拟合及测试集预测。两个独立进程各预热一次、计时三次。"
        "先在每个进程内取中位数，再取两轮平均值。各配置的保留比例、毫秒数及配对时间比报告中位数。"
        "时间比为前者除以后者，小于 1 表示前者更快。合计耗时按每组执行一次求和。", "",
        "达标要求至少删一列、得分比全特征最多下降 0.02 个指标单位且两轮均快于全特征。全留计失败。"
        "更快和更慢均要求两轮一致。得分差绝对值不超过 10⁻¹² 计平。", "",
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

    lines.extend(["## V6 相对各对照的得分与耗时", "", "胜、平、负按 V6 得分减去对照得分计算。时间比以 V6 为分子。", ""])
    table(lines, ["范围", "对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢", "选列比", "总耗时比"], (
        [title, METHODS[other], r.same_support, f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
         f"{r.gain_002} / {r.loss_002}", r.faster, r.slower_both,
         f"{r.median_selection_ratio:.3f}" if other != "full" else "—", f"{r.median_time_ratio:.3f}"]
        for scope, title in SECTORS.items()
        for other in (list(METHODS)[1:] if scope == "all" else CONTROLS)
        for r in direct.loc[[(scope, "v6", other)]].itertuples()))

    lines.extend(["## 未校正版与各对照的配对结果", "",
                  "以未校正版为分子，覆盖全部 426 组。得分提高且更快要求两次计时均胜出。", ""])
    table(lines, ["对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "得分提高且更快", "选列比", "总耗时比"], (
        [METHODS[other], r.same_support, f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
         f"{r.gain_002} / {r.loss_002}", r.faster, r.slower_both, r.higher_faster,
         f"{r.median_selection_ratio:.3f}" if other != "full" else "—", f"{r.median_time_ratio:.3f}"]
        for other in METHODS if other != "unadjusted"
        for r in direct.loc[[("all", "unadjusted", other)]].itertuples()))
    lines.extend(["## 残差计算与换列", "", "两版 V6 分别与 V4 配对。换列胜平负只统计列集发生变化的配置。预算和换入列数均为合计。"
                  "时间比覆盖该范围的全部配置。最后一列只在列集相同的配置上累加各版本选列耗时减去 V4 选列耗时。", ""])
    table(lines, ["范围", "方法", "组数", "激活组数", "预算", "换入列数", "换列组数", "换列胜 / 平 / 负",
                  "换列增 / 降至少 0.02", "选列比", "总耗时比", "未换列选列增量 ms"], (
        [title, METHODS[name], r.n, int(t.activated), int(t.budget), int(t.exchanged), r.changed,
         f"{r.changed_wins} / {r.changed_ties} / {r.changed_losses}", f"{r.changed_up_002} / {r.changed_down_002}",
         f"{r.median_selection_ratio:.3f}", f"{r.median_time_ratio:.3f}", f"{r.unchanged_select_cost_ms:+.3f}"]
        for scope, title in RANGES.items() for name in RESIDUAL for t in [totals.loc[(scope, name)]]
        for r in direct.loc[[(scope, name, "v4")]].itertuples()))

    lines.extend(["## 主实验各指标的得分损失", "", "按配置计算全特征得分减去选列得分，再分别取中位数。负值表示改善。", ""])
    labels = [m for m in METHODS if m != "full"]
    table(lines, ["指标", "组数", *[METHODS[m] for m in labels]], (
        [metric, len(g), *[f"{(g.score_full - g['score_'+m]).median():+.5f}" for m in labels]]
        for metric, g in delta.loc[delta.panel.eq("main")].groupby("metric")))

    lines.extend(["## 有换列的数据集及全部光谱回归任务", "",
                  "同一来源、数据集和指标下按全部配置计算平均得分。换列、得分差、胜平负和总耗时比均比较校正后的 V6 与 V4。", ""])
    table(lines, ["来源", "数据集", "指标", "换列 / 总组数", "胜 / 平 / 负", "V4", "V6 未校正", "V6", "得分差",
                  "同宽边际", "同宽随机", "全特征", "总耗时比"], dataset_changes(delta))
    lines.extend(["## 两轮总耗时与大任务影响", "", "单位为秒。前两列时间为两轮各自的全部配置合计，后两列为排除指定数据集后的两轮平均合计。", ""])
    trimmed = ["all/without-isolet", "all/without-isolet/without-cornell_polarity"]
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[name], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *[f"{totals.loc[(scope, name), 'sum_total_ms']/1000:.4f}" for scope in trimmed]]
        for name in METHODS for r in [totals.loc[("all", name)]]))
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
