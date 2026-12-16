"""Summarize paired V5 timings, peer discovery and score changes at the V4 width."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.bounded_peer.report import paired
from research.fused_peer.report import BINS, SECTIONS, groups
from research.peer_validation.report import EPS, time_ratio
from research.selective_peer.report import PANELS, eligible, table


METHODS = {
    "v5": "Single-peer V5", "v4": "Single-peer V4", "random_peer": "随机同伴",
    "v1": "Single-peer V1", "marginal_fixed": "同宽边际", "marginal_own": "自主边际",
    "F_v3": "同宽 F", "random_v3": "同宽随机选列", "full": "全特征",
}
DISCOVERY = ("v5", "random_peer")
CONTROLS = ("v4", "random_peer")
COUNTS = ("considered", "verified", "bounded", "accepted", "exchanged")
META = ["panel", "cohort", "dataset", "fold", "seed", "task", "metric", "p"]


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one row per configuration and method")
    ref, full = arms["v4"], arms["full"]
    if ref.panel.value_counts().to_dict() != PANELS or set(ref.index) != set(range(sum(PANELS.values()))):
        raise ValueError("Expected the 405 original, 12 transfer and nine holdout cases")
    if not data.k.between(1, data.p).all() or not full.k.equals(ref.p):
        raise ValueError("Invalid selected width")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(data.score) & np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Nonfinite scores or invalid times")
    ids = META + ["n_train", "n_test", "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[ids].equals(ref[ids]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name not in ("v1", "marginal_own", "full") and not rows.k.equals(ref.k):
            raise ValueError(f"Wrong matched width for {name}")
        if name in DISCOVERY:
            for field in COUNTS:
                x = pd.to_numeric(rows[field], errors="raise")
                if not (x.ge(0) & x.mod(1).eq(0)).all():
                    raise ValueError(f"Invalid {name} {field}")
                rows[field] = x.astype(int)
            if not rows.exchanged.gt(0).equals(rows.cols_sha.ne(ref.cols_sha)):
                raise ValueError(f"Exchange counts disagree with support changes for {name}")
            if not (rows.bounded.add(rows.accepted).le(rows.verified)
                    & rows.verified.le(np.ceil(np.sqrt(rows.p)))).all():
                raise ValueError(f"Invalid pair verification counts for {name}")
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["joint"] = eligible(rows, full) & time_ratio(rows, full).lt(1)
    for key in ("considered", "verified"):
        if not arms["v5"][key].equals(arms["random_peer"][key]):
            raise ValueError(f"Unmatched retrieval budget for {key}")
    return {name: arms[name] for name in METHODS}


def compare_support(a, b):
    changed = a.cols_sha.ne(b.cols_sha)
    gain = (a.score - b.score).loc[changed]
    return dict(changed=int(changed.sum()), changed_wins=int(gain.gt(EPS).sum()),
                changed_ties=int(gain.abs().le(EPS).sum()), changed_losses=int(gain.lt(-EPS).sum()),
                changed_up_002=int(gain.ge(.02-EPS).sum()), changed_down_002=int(gain.le(-.02+EPS).sum()),
                joint_method_only=int((a.joint & ~b.joint).sum()),
                joint_other_only=int((~a.joint & b.joint).sum()),
                unchanged_select_cost_ms=(a.select_ms - b.select_ms).loc[~changed].sum())


def summarize(arms, subsets=None):
    methods, pairs = [], []
    if subsets is None:
        subsets = groups(arms["full"])
    for scope, ids in subsets:
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            counts = {key: int(a[key].sum()) for key in COUNTS} if name in DISCOVERY else {}
            methods.append(dict(scope=scope, method=name, comparator="full", sum_select_ms=a.select_ms.sum(),
                                sum_total_ms=a.total_ms.sum(), reduced_score_ok=int(ok.sum()), **counts,
                                **{f"joint_save_{p}": int((ok & ratio.lt(1-p/100)).sum()) for p in (5, 10, 20)},
                                **paired(a, full, full)))
        for name, others in (("v5", METHODS), ("random_peer", ("v4",))):
            a = rows[name]
            for other in others:
                if name == other:
                    continue
                b = rows[other]
                pairs.append(dict(scope=scope, method=name, comparator=other,
                                  **compare_support(a, b), **paired(a, b, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    out = dict(arms["full"][META].items())
    for name, rows in arms.items():
        keys = ("k", "score", "joint", "select_ms", "total_ms")
        for col in keys + (COUNTS if name in DISCOVERY else ()):
            out[f"{col}_{name}"] = rows[col]
    for name, other in (("v5", "v4"), ("v5", "random_peer"), ("random_peer", "v4"),
                        ("v5", "v1"), ("v5", "marginal_fixed")):
        a, b = arms[name], arms[other]
        label = f"{name}_vs_{other}"
        out[f"changed_{label}"] = a.cols_sha.ne(b.cols_sha)
        out[f"score_delta_{label}"] = a.score - b.score
        out[f"selection_ratio_{label}"] = a.select_ms / b.select_ms.replace(0, np.nan)
        out[f"time_ratio_{label}"] = a.total_ms / b.total_ms
        out[f"faster_{label}"] = time_ratio(a, b).lt(1)
        out[f"slower_{label}"] = time_ratio(b, a).lt(1)
    return pd.DataFrame(out)


def markdown(methods, pairs, delta):
    lines = [
        "# Single-peer V5 配对实验", "",
        "V5 与随机同伴都保持 V4 的列数。随机同伴在已选列和未选列中分别置换候选列身份，保留候选结构和核验预算。同宽随机选列直接随机抽取特征。同宽边际、F 和随机选列共用 V4 的列数。V1 和自主边际自行选宽。", "",
        "总耗时从选列开始，包括同伴搜索、取列、预处理、拟合和测试集预测。两个进程各预热一次、计时三次。每进程取中位数，再取两进程平均值。毫秒列与保留比例按配置取中位数，合计秒数按每组执行一次求和。时间比在每组内相除再取中位数，低于 1 表示分子更快。", "",
        "达标需至少删一列、得分比全特征低至多 0.02 个指标单位、两个进程均快于全特征。全留计失败。更快和更慢均要求两轮方向一致。得分差绝对值不超过 10⁻¹² 计平。重复种子可能共用测试集，统计单位为配置。", "",
    ]
    for key, title in SECTIONS.items():
        rows = methods.loc[methods.scope.eq(key)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "选列合计 s", "总计 s", "总耗时 / 全特征",
                      "删列且保分", "达标", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok, r.joint_full, r.joint_save_10]
            for r in rows.itertuples()))

    lines.extend(["## V5 与各对照的配对差异", ""])
    table(lines, ["对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢", "选列比", "总耗时比"], (
        [METHODS[r.comparator], r.same_support, f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
         f"{r.gain_002} / {r.loss_002}", r.faster, r.slower_both,
         f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—", f"{r.median_time_ratio:.3f}"]
        for r in pairs.loc[pairs.scope.eq("all") & pairs.method.eq("v5")].itertuples()))

    lines.extend(["## 同伴搜索与换列", "",
                  "分档按输入列数划分，包含主实验及补充实验。同一列对在多个签名分段中命中会重复计入候选。验证数统计计算列对统计量的次数，上界排除发生在这些统计量算出之后。接受数统计通过门槛的列对，部分因重叠或替换位置不足未换入。换入列合计与换列组数都以 V4 的最终列集为参照。最后一列只对未换列的配置累加该方法相对 V4 增加的选列时间。", ""])
    totals = methods.set_index(["scope", "method"])
    direct = pairs.set_index(["scope", "method", "comparator"])
    ranges = {**SECTIONS, **{f"all/{label}": label for label in BINS}}
    table(lines, ["范围", "方法", "组数", "候选合计", "验证合计", "上界排除", "接受合计", "换入列合计", "换列组数", "未换列选列增量 ms"], (
        [title, METHODS[arm], int(t.n), *(int(t[k]) for k in COUNTS), int(r.changed),
         f"{r.unchanged_select_cost_ms:+.3f}"]
        for key, title in ranges.items() for arm in DISCOVERY
        for t, r in [(totals.loc[(key, arm)], direct.loc[(key, arm, "v4")])]))

    lines.extend(["## 换列是否提高得分", "",
                  "将 V5 与各对照逐一配对。换列仅指 V5 与该对照返回的列集不同。时间比覆盖该范围全部配置。", ""])
    table(lines, ["范围", "对照", "全组胜 / 平 / 负", "换列 / 总组数", "换列胜 / 平 / 负", "换列增 / 降至少 0.02",
                  "选列比", "总耗时比"], (
        [title, METHODS[other], f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
         f"{r.changed} / {r.n}", f"{r.changed_wins} / {r.changed_ties} / {r.changed_losses}",
         f"{r.changed_up_002} / {r.changed_down_002}", f"{r.median_selection_ratio:.3f}", f"{r.median_time_ratio:.3f}"]
        for key, title in ranges.items() for other in CONTROLS
        for r in direct.loc[[(key, "v5", other)]].itertuples()))
    lines.extend(["主实验各指标分别计算全特征得分减去选列后得分的中位数。负值表示改善。", ""])
    labels = [name for name in METHODS if name != "full"]
    table(lines, ["指标", "组数", *[METHODS[m] for m in labels]], (
        [metric, len(g), *[f"{(g.score_full-g['score_'+m]).median():+.5f}" for m in labels]]
        for metric, g in delta.loc[delta.panel.eq("main")].groupby("metric")))

    changed = delta.loc[delta.changed_v5_vs_v4].sort_values("score_delta_v5_vs_v4", ascending=False)
    lines.extend(["## V5 相对 V4 的全部换列记录", "",
                  f"共 {len(changed)} 组。表中得分差和选列增量均为 V5 减 V4。总耗时比小于 1 表示 V5 更快。"
                  "同一数据集可在不同划分或种子下重复出现。其余配置的列集未变。", ""])
    if not changed.empty:
        table(lines, ["配置", "数据集", "种子", "指标", "K / p", "换入列", "V4", "V5", "得分差",
                      "选列增量 ms", "总耗时比"], (
            [i, r.dataset, r.seed, r.metric, f"{r.k_v5} / {r.p}", r.exchanged_v5,
             f"{r.score_v4:.6f}", f"{r.score_v5:.6f}", f"{r.score_delta_v5_vs_v4:+.6f}",
             f"{r.select_ms_v5-r.select_ms_v4:+.3f}", f"{r.time_ratio_v5_vs_v4:.3f}"]
            for i, r in changed.iterrows()))
    for other in CONTROLS:
        change = delta[f"score_delta_v5_vs_{other}"]
        large = delta.loc[change.abs().ge(.02-EPS)]
        lines.extend([f"### V5 相对{METHODS[other]}的较大得分变化", "",
                      f"绝对变化至少为 0.02 的有 {len(large)} 组。得分差为 V5 减对照。", ""])
        if not large.empty:
            rows = large.sort_values(change.name)
            examples = pd.concat([rows.loc[rows[change.name].lt(0)].head(6),
                                  rows.loc[rows[change.name].gt(0)].tail(6).iloc[::-1]])
            lines.extend(["分别列出降幅和增幅最大的至多六组。", ""])
            table(lines, ["配置", "数据集", "种子", "指标", "列数", "对照", "V5", "得分差", "总耗时比"], (
                [i, r.dataset, r.seed, r.metric, r.k_v5, f"{r['score_'+other]:.5f}",
                 f"{r.score_v5:.5f}", f"{change[i]:+.5f}", f"{r['time_ratio_v5_vs_'+other]:.3f}"]
                for i, r in examples.iterrows()))

    lines.extend(["## 大任务对总耗时的影响", "", "依次排除 ISOLET 和 Cornell Polarity。主表仍保留全部配置。", ""])
    exclusions = {"all": "无", "all/without-isolet": "ISOLET",
                  "all/without-isolet/without-cornell_polarity": "ISOLET 和 Cornell Polarity"}
    compared = ("v5", "v4", "random_peer", "v1", "marginal_fixed", "marginal_own")
    table(lines, ["排除", "剩余组数", *[METHODS[m]+" (s)" for m in compared]], (
        [title, int(totals.loc[(scope, "v5"), "n"]),
         *[f"{totals.loc[(scope, m), 'sum_total_ms']/1000:.4f}" for m in compared]]
        for scope, title in exclusions.items()))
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
