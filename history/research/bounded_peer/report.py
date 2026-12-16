"""Validate V3 measurements and report paired end-to-end costs and support changes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.peer_validation.report import EPS, compare, time_ratio
from research.selective_peer.report import PANELS, eligible, scopes, table


METHODS = {
    "v3": "Single-peer V3", "v1": "Single-peer V1", "unpruned": "V3 不剪枝",
    "v2": "Single-peer V2", "marginal_fixed": "同宽边际", "marginal_own": "自主边际",
    "F_v3": "同宽 F", "random_v3": "同宽随机", "full": "全特征",
}
COUNTS = ["evaluated", "positive", "k_lo", "k_hi", "resolved", "skipped", "zero"]
SECTIONS = {"all": "全部配置", "main": "主实验", "extra": "补充实验",
            "main/p>2048": "主实验中超过 2,048 列的配置"}


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one measurement pair per method and configuration")
    v3 = arms["v3"]
    if v3.panel.value_counts().to_dict() != PANELS:
        raise ValueError("Expected 405 main, 12 transfer and nine holdout configurations")
    if not data.k.between(1, data.p).all() or not arms["full"].k.eq(v3.p).all():
        raise ValueError("Invalid width")
    for proc in (1, 2):
        start, end = data[f"select_ms{proc}"], data[f"total_ms{proc}"]
        if not (np.isfinite(data.score) & np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid score or timing")
    identity = ["panel", "cohort", "dataset", "fold", "seed", "p", "task", "metric",
                "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[identity].equals(v3[identity]):
            raise ValueError(f"Unpaired data for {name}")
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
    for name in ("unpruned", "marginal_fixed", "F_v3", "random_v3"):
        if not arms[name].k.equals(v3.k):
            raise ValueError(f"Width differs from V3 for {name}")
    exact = ["cols_sha", "pred_sha", "decision_sha", "score"]
    if not arms["unpruned"][exact].equals(v3[exact]):
        raise ValueError("Pruning changed selections, predictions or scores")
    for field in COUNTS:
        x = pd.to_numeric(v3[field], errors="raise")
        if not (x.between(0, 1 if field == "resolved" else v3.p) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid {field}")
        v3[field] = x.astype(int)
    if not v3.k.between(v3.k_lo, v3.k_hi).all() or not v3.k_lo.ge(1).all():
        raise ValueError("K outside its interval")
    wide = v3.loc[v3.p.gt(32)]
    if not ((wide.evaluated + wide.skipped).eq(wide.p) & (wide.zero + wide.positive).eq(wide.p)
            & wide.skipped.ge(wide.zero)).all():
        raise ValueError("Inconsistent conditional evaluation counts")
    certified = wide.loc[wide.resolved.eq(1)]
    if not (certified.k_lo.eq(certified.k_hi) & certified.skipped.gt(certified.zero)).all():
        raise ValueError("A K certificate must determine the width and skip a nonempty positive tail")
    return arms


def paired(a, b, full):
    # Keep the historical, more conservative max-of-two ratios for auditing.
    row = compare(a, b, full)
    for key, col in (("time", "total_ms"), ("selection", "select_ms")):
        metric = f"median_{key}_ratio"
        row[f"conservative_{metric}"] = row[metric]
        row[metric] = (a[col] / b[col]).median() if b[col].gt(0).all() else np.nan
    row["same_prediction"] = int(a.pred_sha.eq(b.pred_sha).sum())
    row["saved_total_ms"] = (b.total_ms - a.total_ms).sum()
    row["saved_select_ms"] = (b.select_ms - a.select_ms).sum()
    return row


def summarize(arms):
    methods, pairs = [], []
    ref = arms["full"]
    groups = {"all": ref.index, "extra": ref.index[ref.panel.ne("main")], **dict(scopes(ref))}
    for scope, ids in groups.items():
        full, v3 = ref.loc[ids], arms["v3"].loc[ids]
        success = eligible(v3, full) & time_ratio(v3, full).lt(1)
        for name in METHODS:
            a = arms[name].loc[ids]
            ratio, ok = time_ratio(a, full), eligible(a, full)
            methods.append(dict(scope=scope, method=name, comparator="full",
                                sum_select_ms=a.select_ms.sum(), sum_total_ms=a.total_ms.sum(),
                                reduced_score_ok=int(ok.sum()),
                                **{f"joint_save_{p}": int((ok & ratio.lt(1-p/100)).sum()) for p in (5, 10, 20)},
                                **paired(a, full, full)))
            if name != "v3":
                other = ok & ratio.lt(1)
                pairs.append(dict(scope=scope, method="v3", comparator=name,
                                  joint_v3_only=int((success & ~other).sum()),
                                  joint_other_only=int((other & ~success).sum()),
                                  **paired(v3, a, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    a, b, full = arms["v3"], arms["v1"], arms["full"]
    out = a[["panel", "cohort", "dataset", "fold", "seed", "task", "metric", "p", *COUNTS]].copy()
    out["certified"] = (a.skipped - a.zero).where(a.resolved.eq(1), 0)
    out["constant_panel"] = a.p.gt(32) & a.resolved.eq(0) & a.evaluated.eq(0) & a.positive.gt(0)
    out["same_support"] = a.cols_sha.eq(b.cols_sha)
    out["same_prediction"] = a.pred_sha.eq(b.pred_sha)
    out["score_delta"] = a.score - b.score
    for name, x in arms.items():
        out[f"k_{name}"], out[f"score_{name}"] = x.k, x.score
        out[f"joint_{name}"] = eligible(x, full) & time_ratio(x, full).lt(1)
        out[f"total_ms_{name}"], out[f"select_ms_{name}"] = x.total_ms, x.select_ms
        if name != "v3":
            out[f"time_ratio_{name}"] = a.total_ms / x.total_ms
            out[f"selection_ratio_{name}"] = a.select_ms / x.select_ms.replace(0, np.nan)
            out[f"faster_{name}"] = time_ratio(a, x).lt(1)
            out[f"slower_{name}"] = time_ratio(x, a).lt(1)
    return out


def sensitivity(arms):
    main = arms["v3"].panel.eq("main")
    labels = arms["v3"].loc[main, "dataset"]
    clocks = ["total_ms1", "total_ms2"]
    times = arms["v3"].loc[main, clocks]
    for name in ("v1", "unpruned"):
        other = arms[name].loc[main, clocks]
        saved = (other - times).mean(axis=1).groupby(labels).sum()
        leaders = saved[saved.gt(0)].nlargest(2).index
        for i in range(len(leaders) + 1):
            keep = ~labels.isin(leaders[:i])
            diff = (times - other).loc[keep].sum()
            yield [METHODS[name], "、".join(leaders[:i]) or "无", int(keep.sum()),
                   f"{other.loc[keep].sum().mean()/1000:.4f}", f"{times.loc[keep].sum().mean()/1000:.4f}",
                   *(f"{value:+.1f}" for value in diff)]


def pruning_rows(delta):
    wide = delta.loc[delta.p.gt(32)]
    for label, g in [("全部宽表", wide), ("主实验宽表", wide.loc[wide.panel.eq("main")]),
                     ("补充宽表", wide.loc[wide.panel.ne("main")]),
                     ("33–128", wide.loc[wide.p.le(128)]),
                     ("129–512", wide.loc[wide.p.between(129, 512)]),
                     ("513–2048", wide.loc[wide.p.between(513, 2048)]),
                     (">2048", wide.loc[wide.p.gt(2048)])]:
        if g.empty:
            continue
        yield [label, len(g), int(g.resolved.sum()), int(g.k_lo.lt(g.k_hi).sum()), int(g.constant_panel.sum()),
               f"{g.certified.sum()/g.p.sum():.2%}", f"{g.zero.sum()/g.p.sum():.2%}", f"{(g.evaluated/g.p).median():.2%}",
               f"{g.selection_ratio_unpruned.median():.3f}", f"{g.time_ratio_unpruned.median():.3f}",
               int(g.faster_unpruned.sum()), int(g.slower_unpruned.sum())]


def positive_tail_rows(delta):
    wide = delta.loc[delta.p.gt(32)]
    normal = wide.loc[wide.positive.gt(0) & ~wide.constant_panel]
    for label, g in [("无零增益列，含补算", normal.loc[normal.zero.eq(0)]),
                     ("无零增益列且 K 剪枝", normal.loc[normal.zero.eq(0) & normal.resolved.eq(1)]),
                     ("所有 K 剪枝", normal.loc[normal.resolved.eq(1)]),
                     ("K 区间跨整数", normal.loc[normal.k_lo.lt(normal.k_hi)]),
                     ("常量同伴", wide.loc[wide.constant_panel])]:
        if g.empty:
            continue
        yield [label, len(g), f"{(g.certified / g.positive).median():.2%}",
               f"{g.selection_ratio_unpruned.median():.3f}",
               f"{g.time_ratio_unpruned.median():.3f}",
               f"{(g.select_ms_v3 - g.select_ms_unpruned).sum():+.3f}",
               int(g.faster_unpruned.sum()), int(g.slower_unpruned.sum())]


def markdown(methods, pairs, delta, arms):
    lines = [
        "# Single-peer V3 配对实验", "",
        "V3 与不剪枝的 V3 在全部 426 组上的列数、所选列、预测、决策值及得分一致。两者都根据同伴得分选宽并采用数值修复。V1 使用论文实现。V2 和自主边际法按边际增益选宽。同宽边际、F 和随机直接使用 V3 的列数。", "",
        "时间覆盖选列、取列、预处理、拟合和预测。每个进程预热一次、计时三次，取中位数，再对两进程求平均。毫秒和保留比例按配置取中位数，合计秒数按每组执行一次求和。时间比先在各配置上用上述平均时间相除，再取中位数。小于 1 表示分子方法更快。", "",
        "三项达标要求至少删一列、得分比全特征最多低 0.02 个指标单位、两个进程均快于全特征。全留计失败。更快和更慢均要求两个进程方向一致。胜平负按得分计算，绝对差不超过 10⁻¹² 计平。部分种子共用测试集，统计单位为配置。", "",
    ]
    for key, title in SECTIONS.items():
        rows = methods.loc[methods.scope.eq(key)]
        group = pairs.loc[pairs.scope.eq(key)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "合计 s", "总耗时 / 全特征",
                      "删列且保分", "三项达标", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_total_ms / 1000:.3f}", f"{r.median_time_ratio:.3f}",
             r.reduced_score_ok, r.joint_full, r.joint_save_10] for r in rows.itertuples()))
        table(lines, ["V3 对照", "同列数", "同列集", "同预测", "胜 / 平 / 负", "更快", "更慢",
                      "V3 选列 / 对照", "V3 总耗时 / 对照"], (
            [METHODS[r.comparator], r.same_k, r.same_support, r.same_prediction,
             f"{r.score_wins} / {r.score_ties} / {r.score_losses}", r.faster, r.slower_both,
             f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
             f"{r.median_time_ratio:.3f}"] for r in group.itertuples()))
        if key == "extra":
            table(lines, ["数据集", "指标", "组数", "V1 得分", "V3 得分", "V3 总耗时 / V1",
                          "达标 V1 → V3"], (
                [dataset, metric, len(g), f"{g.score_v1.median():.5f}", f"{g.score_v3.median():.5f}",
                 f"{g.time_ratio_v1.median():.3f}", f"{g.joint_v1.sum()} → {g.joint_v3.sum()}"]
                for (dataset, metric), g in delta.loc[delta.panel.ne("main")].groupby(["dataset", "metric"])))
    lines.extend(["## 直接约束 K 的效果", "",
                  "仅统计超过 32 列的配置，按特征数分档时包含主实验及补充实验。K 剪枝要求上下界确定同一列数、排名确定且至少跳过一列正增益特征。K 未定指补算前上下界仍有差距。常量同伴只统计所有同伴均为常量且存在正增益特征的配置。这几类未覆盖所有配置。", "",
                  "剪枝占比只统计由 K 和排名共同确定后跳过的正增益列。剪枝占比和零增益占比的分母均为组内输入列数之和。实际投票比例按配置取中位数。时间与不剪枝的 V3 比较。", ""])
    table(lines, ["特征数", "组数", "K 剪枝组", "K 未定组", "常量同伴组", "剪枝占比", "零增益占比", "实际投票",
                  "选列比", "总耗时比", "更快", "更慢"], pruning_rows(delta))
    lines.extend(["### 去掉零增益列和常量同伴的影响", "",
                  "第一行保留每列都有正边际增益且同伴不全为常量的配置，包括尝试后补算的代价。第二行仅看其中成功剪枝的配置。分组相互重叠。正增益剪枝率按每组由 K 确定后跳过的列数除以正增益列数，再取中位数。选列差是 V3 减不剪枝版的合计时间。", ""])
    table(lines, ["条件", "组数", "正增益剪枝率", "选列比", "总耗时比", "选列差 ms", "更快", "更慢"],
          positive_tail_rows(delta))
    lines.extend(["## 主实验总耗时对个别数据集的敏感性", "",
                  "针对每个对照依次排除 V3 合计节省最多的两个数据集，最后两列为每轮 V3 总耗时减对照总耗时。负值表示 V3 更快。主实验仍保留全部配置。", ""])
    table(lines, ["对照", "排除数据集", "组数", "对照合计 s", "V3 合计 s", "第一轮差 ms", "第二轮差 ms"],
          sensitivity(arms))
    lines.extend(["## V3 与 V1 的选列差异", ""])
    changed = delta.loc[~delta.same_support]
    if changed.empty:
        lines.extend(["全部配置选列一致。", ""])
    else:
        lines.extend([f"共 {len(changed)} 组选列不同。按得分差绝对值从大到小列出最多 20 组，得分差为 V3 减 V1。", ""])
        table(lines, ["配置", "数据集", "种子", "指标", "列数 V1 → V3", "V1", "V3", "得分差", "总耗时比"], (
            [r.Index, r.dataset, r.seed, r.metric, f"{r.k_v1} → {r.k_v3}", f"{r.score_v1:.6f}",
             f"{r.score_v3:.6f}", f"{r.score_delta:+.6f}", f"{r.time_ratio_v1:.3f}"]
            for r in changed.sort_values("score_delta", key=abs, ascending=False).head(20).itertuples()))
    lines.extend(["[逐配置变化](changes.csv) · [按数据集汇总](methods.csv) · [V3 直接比较](comparison.csv) · [配对计时](paired.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    summary = markdown(methods, pairs, delta, arms)
    methods.to_csv(folder / "methods.csv", index=False)
    pairs.to_csv(folder / "comparison.csv", index=False)
    delta.to_csv(folder / "changes.csv")
    (folder / "summary.md").write_text(summary, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
