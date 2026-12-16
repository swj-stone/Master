"""Matched-width V9 selection, changed supports, timing variability and test results."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.crossfit_peer.report import (
    CLOCKS, EPS, META, METHODS as PRIOR, PANELS, SECTORS, compare_support,
    eligible, groups, paired, table, time_ratio, wtl,
)


METHODS = {"v9": "Single-peer V9", **PRIOR}
COUNTS = ("probed", "anchors", "budget", "exchanged", "adaptive")
TOLERANCES = (0, .005, .01, .02, .05, .10, np.inf)
PAIRS = [(a, b) for a in ("v9", "unadjusted") for b in METHODS if b != a]
CONTROLS = ("unadjusted", "v4", "marginal_fixed", "v8")


def validate_counts(rows, base, fallback, chosen):
    for field in COUNTS:
        x = pd.to_numeric(rows[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V9 counter {field}")
        rows[field] = x.astype(int)
    if not (rows.probed.le(1) & rows.adaptive.le(rows.probed)
            & rows.anchors.between(3 * rows.adaptive, np.minimum(rows.k, 8))
            & (rows.adaptive.eq(1) | chosen.eq(fallback))
            & rows.budget.le(np.minimum(rows.k, rows.p - rows.k))
            & rows.exchanged.le(rows.budget) & rows.exchanged.gt(0).eq(chosen.ne(base))).all():
        raise ValueError("Inconsistent V9 exchange counts or support hashes")


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one paired observation per method and configuration")
    ref, full, v9 = arms["v4"], arms["full"], arms["v9"]
    if ref.panel.value_counts().to_dict() != PANELS or set(ref.index) != set(range(sum(PANELS.values()))):
        raise ValueError("Expected 405 original, 12 transfer and nine supplementary cases")
    if not data.k.between(1, data.p).all() or not full.k.equals(ref.p):
        raise ValueError("Invalid selected width")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(data.score) & np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid score or clock")
    identity = META + ["n_train", "n_test", "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[identity].equals(ref[identity]):
            raise ValueError(f"Unpaired input for {name}")
        if name not in ("v1", "marginal_own", "full") and not rows.k.equals(ref.k):
            raise ValueError(f"Wrong matched width for {name}")
        same = rows.cols_sha.eq(v9.cols_sha)
        exact = ["score", "pred_sha", "decision_sha"]
        if not rows.loc[same, exact].equals(v9.loc[same, exact]):
            raise ValueError(f"V9 and {name} disagree on identical supports")
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["joint"] = eligible(rows, full) & time_ratio(rows, full).lt(1)

    validate_counts(v9, ref.cols_sha, arms["unadjusted"].cols_sha, v9.cols_sha)
    return {name: arms[name] for name in METHODS}


def summarize(arms, subsets=None):
    methods, pairs = [], []
    for scope, ids in (groups(arms["full"]) if subsets is None else subsets):
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            saved = (full.score - a.score)[a.k.lt(a.p) & ratio.lt(1)]
            counts = {key: int(a[key].sum()) for key in COUNTS} if name == "v9" else {}
            methods.append(dict(scope=scope, method=name, comparator="full", sum_select_ms=a.select_ms.sum(),
                                sum_total_ms=a.total_ms.sum(), reduced_score_ok=int(ok.sum()), **counts,
                                mean_total_ms=a.total_ms.mean(), p95_total_ms=a.total_ms.quantile(.95),
                                **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_loss_{t}": int(saved.le(t + EPS).sum()) for t in TOLERANCES},
                                **{f"joint_save_{p}": int((ok & ratio.lt(1-p/100)).sum()) for p in (5, 10, 20)},
                                **paired(a, full, full)))
        for name, other in PAIRS:
            a, b = rows[name], rows[other]
            pairs.append(dict(scope=scope, method=name, comparator=other,
                              **compare_support(a, b), **paired(a, b, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    out = dict(arms["full"][META + ["n_train", "n_test"]].items())
    for name, rows in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name == "v9" else ()):
            out[f"{col}_{name}"] = rows[col]
    for name, other in PAIRS:
        a, b = arms[name], arms[other]
        suffix = f"{name}_vs_{other}"
        out[f"changed_{suffix}"] = a.cols_sha.ne(b.cols_sha)
        out[f"score_delta_{suffix}"] = a.score - b.score
        out[f"selection_ratio_{suffix}"] = a.select_ms / b.select_ms.replace(0, np.nan)
        out[f"time_ratio_{suffix}"] = a.total_ms / b.total_ms
        out[f"faster_{suffix}"] = time_ratio(a, b).lt(1)
        out[f"slower_{suffix}"] = time_ratio(b, a).lt(1)
    return pd.DataFrame(out)


def split_effects(delta):
    for name in CONTROLS:
        changed = delta["changed_v9_vs_" + name]
        for label, g in (("相同", delta[~changed]), ("不同", delta[changed])):
            if g.empty:
                continue
            a, b = g.joint_v9, g["joint_" + name]
            yield [METHODS[name], label, len(g), wtl(g["score_delta_v9_vs_" + name]),
                   a.sum(), b.sum(), f"{(a & ~b).sum()} / {(~a & b).sum()}",
                   f"{(g.select_ms_v9 - g['select_ms_' + name]).sum():+.3f}",
                   f"{(g.total_ms_v9 - g['total_ms_' + name]).sum():+.3f}",
                   f"{g['time_ratio_v9_vs_' + name].median():.4f}"]


def path_name(probed, adaptive):
    return "自适应" if adaptive else ("探测后回退 V6" if probed else "保留初选")


def activity(delta):
    for title, sub in (("全部", delta), ("主实验", delta[delta.panel.eq("main")]),
                       ("补充", delta[delta.panel.ne("main")]), ("超过 2,048 列", delta[delta.p.gt(2048)])):
        keys = [sub.probed_v9, sub.adaptive_v9, sub.exchanged_v9.gt(0)]
        for (probed, adaptive, changed), g in sub.groupby(keys):
            yield [title, path_name(probed, adaptive), "是" if changed else "否", len(g),
                   g.anchors_v9.sum(), g.budget_v9.sum(), g.exchanged_v9.sum(),
                   wtl(g.score_delta_v9_vs_v4), wtl(g.score_delta_v9_vs_unadjusted),
                   *(f"{(g[col + '_v9'] - g[col + '_' + b]).sum():+.3f}"
                     for b in ("v4", "unadjusted") for col in ("select_ms", "total_ms"))]


def dataset_rows(delta):
    for (panel, cohort, name, metric), g in delta.groupby(["panel", "cohort", "dataset", "metric"]):
        yield [f"{panel}/{cohort}", name, metric, len(g), g.probed_v9.sum(), g.adaptive_v9.sum(), g.exchanged_v9.gt(0).sum(),
               f"{g.score_v9.mean():.5f}", f"{g.score_full.mean():.5f}",
               *(f"{g['score_delta_v9_vs_' + b].mean():+.5f}" for b in CONTROLS),
               wtl(g.score_delta_v9_vs_unadjusted), f"{g.time_ratio_v9_vs_unadjusted.median():.3f}"]


def markdown(methods, pairs, delta):
    lines = ["# Single-peer V9 配对实验", "",
             "计数单位为配置，部分配置共用测试集。V9 的实际换列数以 V4 初选为参照。"
             "下文 V6 均指未校正版。V4、V6、V7、V8、V9 各自计算列数并逐组核对一致。"
             "同宽边际、F 和随机选列直接使用 V4 的列数，耗时不含选宽。V1 与自主边际自行选宽。"
             "随机选列每个配置抽一次，多次计时固定子集。光谱和高维表与主表有重叠。", "",
             "选列、取列、预处理、拟合、预测均计入总耗时。两轮独立进程各预热后计时三次，第二轮反转执行顺序。"
             "计时先取进程内中位数，再取两轮均值。保留比例、毫秒数和配对时间比按配置取中位数。"
             "合计按每个配置执行一次求和。", "",
             "达标要求删列、比全特征得分最多低 0.02 个指标单位、两轮均比全特征快。全留计失败。"
             "更快和更慢均要求两轮一致。得分差绝对值不超过 10⁻¹² 计平。计数只作描述。", ""]
    for scope, title in SECTORS.items():
        rows = methods[methods.scope.eq(scope)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "选列合计 s", "总计 s", "总耗时 / 全特征",
                      "删列且保分", "达标", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok, r.joint_full, r.joint_save_10]
            for r in rows.itertuples()))

    lines.extend(["## 改变可接受的得分损失", "",
                  "各列为相对全特征的得分损失上限，以指标原值之差计算。表中计数仍要求删列且两轮均更快。", ""])
    table(lines, ["方法", *(f"{t:g}" if np.isfinite(t) else "不限" for t in TOLERANCES)], (
        [METHODS[row.method], *(row[f"joint_loss_{t}"] for t in TOLERANCES)]
        for _, row in methods[methods.scope.eq("all") & methods.method.ne("full")].iterrows()))
    lines.extend(["## 同一配置上的得分和耗时", "",
                  "时间比以本行前者为分子。仅前者达标和仅对照达标均相对全特征模型判断。", ""])
    table(lines, ["范围", "方法", "对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "分高且更快", "选列比", "总耗时比", "仅前者 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.method], METHODS[r.comparator], r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope == "all" or
        (r.scope in SECTORS and r.method == "v9" and r.comparator in CONTROLS)))

    lines.extend(["## 更换列集的效果与计时差异", "",
                  "列集相同的配置已核对预测与分数，达标变化只来自计时。按 V9 与每种对照分别分组。"
                  "选列与总时间差按配置求和，差值为 V9 减对照。", ""])
    table(lines, ["对照", "列集", "组数", "得分胜 / 平 / 负", "V9 达标", "对照达标", "仅 V9 / 仅对照",
                  "选列差 ms", "总耗时差 ms", "总耗时比中位数"], split_effects(delta))
    lines.extend(["## 探测与换列的开销", "",
                  "在初选得分最高的至多八列中探测相关性，若未形成自适应代表列组合，回退到 V6。未探测时保留 V4 初选。"
                  "代表列指形成合成同伴的列或回退时 V6 用于残差计算的同伴，和预算、换入列数一起求和。时间差为 V9 减对照后求和，单位为毫秒。"
                  "未换列时的选列差包含两种实现的开销差异和计时波动。", ""])
    table(lines, ["范围", "路径", "换列", "组数", "代表列", "预算", "换入列", "对 V4 胜 / 平 / 负",
                  "对 V6 胜 / 平 / 负", "对 V4 选列差", "对 V4 总耗时差", "对 V6 选列差", "对 V6 总耗时差"], activity(delta))
    lines.extend(["## 逐轮计时和大任务影响", "",
                  "单位为秒。前两列分别合计各轮全部配置，后两列为排除指定数据集后的两轮平均合计。", ""])
    totals = methods.set_index(["scope", "method"])
    trimmed = ("all/without-isolet", "all/without-isolet/without-cornell_polarity")
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[r.method], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *(f"{totals.loc[(scope, r.method), 'sum_total_ms']/1000:.4f}" for scope in trimmed)]
        for r in methods[methods.scope.eq("all")].itertuples()))
    lines.extend(["## 各数据集结果", "",
                  "按来源、数据集和指标取平均得分。探测、形成自适应组合和换列以配置计。得分差为 V9 减各对照，包含未换列配置。"
                  "胜平负和总耗时比均比较 V9 与 V6。", ""])
    table(lines, ["来源", "数据集", "指标", "组数", "探测", "自适应", "换列", "V9", "全特征", "对 V6 差", "对 V4 差",
                  "对同宽边际差", "对 V8 差", "胜 / 平 / 负", "总耗时比"], dataset_rows(delta))
    lines.extend(["[逐组变化](changes.csv) · [方法与分组](methods.csv) · [配对差异](comparison.csv) · "
                  "[配对记录](paired.csv) · [计时明细](raw-timings.csv.gz) · [实验协议](protocol.json)", ""])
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
