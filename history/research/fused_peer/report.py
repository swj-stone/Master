"""Paired timing and independent fixed-width reranking checks for Single-peer V4."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.bounded_peer.report import paired
from research.peer_validation.report import EPS, time_ratio
from research.selective_peer.report import PANELS, eligible, scopes, table


METHODS = {
    "v4": "Single-peer V4", "contrast": "同宽重排", "v3": "Single-peer V3",
    "v1": "Single-peer V1", "v2": "Single-peer V2", "marginal_fixed": "同宽边际",
    "marginal_own": "自主边际", "F_v3": "同宽 F", "random_v3": "同宽随机", "full": "全特征",
}
SECTIONS = {"all": "全部配置", "main": "主实验", "extra": "补充实验", "main/p>2048": "主实验超过 2,048 列"}
BINS = ["p<=32", "33-128", "129-512", "513-2048", "p>2048"]
FOCUS = [("v4", "v1"), ("v4", "v3"), ("contrast", "v3"), ("contrast", "marginal_fixed")]


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one observation per method and case")
    ref = arms["v3"]
    if ref.panel.value_counts().to_dict() != PANELS:
        raise ValueError("Expected 405 main and 12 + 9 supplementary cases")
    if not data.k.between(1, data.p).all() or not arms["full"].k.equals(ref.p):
        raise ValueError("Invalid feature counts")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(data.score) & np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid score or timing")
    identity = ["panel", "cohort", "dataset", "fold", "seed", "task", "metric", "p",
                "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[identity].equals(ref[identity]):
            raise ValueError(f"Unpaired inputs for {name}")
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
        rows["joint"] = eligible(rows, arms["full"]) & time_ratio(rows, arms["full"]).lt(1)
    for name in ("v4", "contrast", "marginal_fixed", "F_v3", "random_v3"):
        if not arms[name].k.equals(ref.k):
            raise ValueError(f"Unexpected width for {name}")
    exact = ["cols_sha", "pred_sha", "decision_sha", "score"]
    if not arms["v4"][exact].equals(ref[exact]):
        raise ValueError("Fusion changed supports or predictions")
    return {name: arms[name] for name in METHODS}


def groups(full):
    yield "all", full.index
    yield "extra", full.index[full.panel.ne("main")]
    yield from scopes(full)
    bins = pd.cut(full.p, [0, 32, 128, 512, 2048, np.inf], labels=BINS)
    for label in BINS:
        yield f"all/{label}", full.index[bins.eq(label)]
    for scope, mask in (("all", full.panel.notna()), ("main", full.panel.eq("main"))):
        for name in ("isolet", "cornell_polarity"):
            mask = mask & full.dataset.ne(name)
            scope += f"/without-{name}"
            yield scope, full.index[mask]


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in groups(arms["full"]):
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            methods.append(dict(scope=scope, method=name, comparator="full", sum_select_ms=a.select_ms.sum(),
                                sum_total_ms=a.total_ms.sum(), reduced_score_ok=int(ok.sum()),
                                **{f"joint_save_{p}": int((ok & ratio.lt(1-p/100)).sum()) for p in (5, 10, 20)},
                                **paired(a, full, full)))
        for name in ("v4", "contrast"):
            a = rows[name]
            for other, b in rows.items():
                if other == name:
                    continue
                change = a.cols_sha.ne(b.cols_sha)
                gain = (a.score - b.score).loc[change]
                pairs.append(dict(scope=scope, method=name, comparator=other,
                                  joint_method_only=int((a.joint & ~b.joint).sum()),
                                  joint_other_only=int((~a.joint & b.joint).sum()),
                                  changed=int(change.sum()), changed_wins=int(gain.gt(EPS).sum()),
                                  changed_ties=int(gain.abs().le(EPS).sum()), changed_losses=int(gain.lt(-EPS).sum()),
                                  changed_up_002=int(gain.ge(.02-EPS).sum()),
                                  changed_down_002=int(gain.le(-.02+EPS).sum()),
                                  **paired(a, b, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    meta = ["panel", "cohort", "dataset", "fold", "seed", "task", "metric", "p"]
    out = dict(arms["full"][meta].items())
    for name, rows in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms"):
            out[f"{col}_{name}"] = rows[col]
    for method, other in FOCUS:
        a, b = arms[method], arms[other]
        label = f"{method}_vs_{other}"
        out[f"changed_{label}"] = a.cols_sha.ne(b.cols_sha)
        out[f"score_delta_{label}"] = a.score - b.score
        out[f"selection_ratio_{label}"] = a.select_ms / b.select_ms.replace(0, np.nan)
        out[f"time_ratio_{label}"] = a.total_ms / b.total_ms
        out[f"faster_{label}"] = time_ratio(a, b).lt(1)
        out[f"slower_{label}"] = time_ratio(b, a).lt(1)
    return pd.DataFrame(out)


def markdown(methods, pairs, delta):
    lines = [
        "# Single-peer V4 配对实验", "",
        "V4 与 V3 在 426 组中的列数、所选列、预测、决策值和得分均一致。同宽重排（contrast）改变排序，保持 V3 的列数。同宽边际、F 和随机直接取得这个列数。自主边际独立选宽。", "",
        "计时覆盖选列、取列、预处理、拟合和预测。两个进程各预热一次、计时三次，取进程内中位数再对两进程求平均。表中毫秒和保留比例为配置中位数，合计秒数按每配置执行一次求和。时间比先在每组内相除再取中位数，低于 1 表示分子方法更快。", "",
        "达标要求至少删一列、得分比全特征最多低 0.02 个指标单位、两个进程均快于全特征。全留计失败。更快和更慢均要求两个进程方向一致。得分绝对差不超过 10⁻¹² 计平。重复种子可能共用测试集，计数单位为配置。", "",
    ]
    for key, title in SECTIONS.items():
        rows = methods.loc[methods.scope.eq(key)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "合计 s", "总耗时 / 全特征",
                      "删列且保分", "达标", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_total_ms/1000:.3f}", f"{r.median_time_ratio:.3f}",
             r.reduced_score_ok, r.joint_full, r.joint_save_10] for r in rows.itertuples()))

    lines.extend(["## V4 与各对照的配对差异", ""])
    table(lines, ["对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢", "选列比", "总耗时比"], (
        [METHODS[r.comparator], r.same_support, f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
         f"{r.gain_002} / {r.loss_002}", r.faster, r.slower_both,
         f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—", f"{r.median_time_ratio:.3f}"]
        for r in pairs.loc[pairs.scope.eq("all") & pairs.method.eq("v4")].itertuples()))

    indexed = pairs.set_index(["scope", "method", "comparator"])
    lines.extend(["## 融合计算与特征数", "", "分档包含主实验和补充实验。更快与更慢均比较总耗时。", ""])
    table(lines, ["特征数", "组数", "对照", "V4 选列比", "V4 总耗时比", "更快", "更慢", "V4 合计节省 ms"], (
        [label, int(r.n), other.upper(), f"{r.median_selection_ratio:.3f}", f"{r.median_time_ratio:.3f}",
         int(r.faster), int(r.slower_both), f"{r.saved_total_ms:+.2f}"]
        for label in BINS for other in ("v1", "v3") for r in [indexed.loc[(f"all/{label}", "v4", other)]]))

    lines.extend(["## 同宽重排的预测价值", "",
                  "以下仅在重排与对应对照的列集不同时统计得分胜负。最后一列的时间比包含该范围的全部配置。", ""])
    table(lines, ["范围", "对照", "换列 / 总组数", "胜 / 平 / 负", "增 / 降至少 0.02", "重排总耗时比"], (
        [title, METHODS[other], f"{int(r.changed)} / {int(r.n)}",
         f"{int(r.changed_wins)} / {int(r.changed_ties)} / {int(r.changed_losses)}",
         f"{int(r.changed_up_002)} / {int(r.changed_down_002)}", f"{r.median_time_ratio:.3f}"]
        for key, title in SECTIONS.items() for other in ("v3", "marginal_fixed")
        for r in [indexed.loc[(key, "contrast", other)]]))
    lines.extend(["主实验按指标分别计算全特征得分减去各方法得分的中位数。负数表示改善。", ""])
    labels = ["v1", "v2", "v4", "contrast", "marginal_fixed", "marginal_own", "F_v3", "random_v3"]
    table(lines, ["指标", "组数", *[METHODS[m] for m in labels]], (
        [metric, len(g), *[f"{(g.score_full-g['score_'+m]).median():+.5f}" for m in labels]]
        for metric, g in delta.loc[delta.panel.eq("main")].groupby("metric")))
    change = delta.score_delta_contrast_vs_v3
    large = delta.loc[change.abs().ge(.02-EPS)]
    if not large.empty:
        lines.extend([f"同宽重排相对 V3 的绝对得分差至少为 0.02 的配置共 {len(large)} 组。按绝对差降序列出前 12 组。", ""])
        table(lines, ["配置", "数据集", "种子", "指标", "列数", "V3", "重排", "差值", "重排总耗时 / V3"], (
            [r.Index, r.dataset, r.seed, r.metric, r.k_v3, f"{r.score_v3:.5f}", f"{r.score_contrast:.5f}",
             f"{r.score_delta_contrast_vs_v3:+.5f}", f"{r.time_ratio_contrast_vs_v3:.3f}"]
            for r in large.sort_values(change.name, key=abs, ascending=False).head(12).itertuples()))

    lines.extend(["## 对大任务的敏感性", "", "分别使用全部配置、去掉 ISOLET、再去掉 Cornell Polarity 的配置，比较总时间。主表仍保留全部配置。", ""])
    names = {"all": "无", "all/without-isolet": "ISOLET",
             "all/without-isolet/without-cornell_polarity": "ISOLET 和 Cornell Polarity"}
    categories = ["v4", "v1", "v3", "contrast", "marginal_fixed"]
    totals = methods.set_index(["scope", "method"])
    table(lines, ["排除", "组数", *[METHODS[m]+" (s)" for m in categories]], (
        [title, int(totals.loc[(key, "v4"), "n"]),
         *[f"{totals.loc[(key, m), 'sum_total_ms'] / 1000:.4f}" for m in categories]]
        for key, title in names.items()))
    lines.extend(["[逐配置变化](changes.csv) · [各方法分组结果](methods.csv) · [配对差异](comparison.csv) · [原始配对记录](paired.csv)", ""])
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
