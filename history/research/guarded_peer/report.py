"""Score, cost and robustness of V10 on paired archived inputs, including all controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.consensus_peer import report as previous
from research.consensus_peer.ranking import rankings
from research.consensus_peer.report import (
    CLOCKS, EPS, META, SECTORS, TOLERANCES, compare_support, eligible,
    groups, paired, table, time_ratio, wtl,
)


ARCHIVE = Path(previous.__file__).parent / "evidence"
METHODS = {"v10": "Single-peer V10", **previous.METHODS}
COUNTS = (*previous.COUNTS, "updates", "screened")
CORE = ("unadjusted", "v7", "v9", "marginal_fixed", "marginal_own")
BY_DATA = ["panel", "cohort", "dataset", "metric"]


def validate_counts(rows, base, fallback, chosen):
    for field in COUNTS:
        x = pd.to_numeric(rows[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V10 counter {field}")
        rows[field] = x.astype(int)
    active = rows.adaptive.eq(1)
    within = (rows.budget.le(np.minimum(rows.k // 2, 8)) & rows.screened.ge(rows.exchanged)
              & rows.updates.ge(rows.exchanged))
    if not (rows.probed.le(1) & rows.adaptive.le(rows.probed)
            & rows.anchors.between(3*rows.adaptive, np.minimum(rows.k, 8))
            & rows.updates.le(8) & (active | chosen.eq(fallback)) & (~active | within)
            & rows.budget.le(np.minimum(rows.k, rows.p - rows.k))
            & rows.exchanged.le(rows.budget) & rows.exchanged.gt(0).eq(chosen.ne(base))).all():
        raise ValueError("Inconsistent V10 exchanges or support hashes")


def load_arms(path):
    old = previous.load_arms(ARCHIVE / "paired.csv")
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
    ref, v10, full = old["v4"], arms["v10"], arms["full"]
    identity = META + ["n_train", "n_test", "train_sha", "target_sha", "test_sha", "truth_sha"]
    predictions = ["pred_sha", "decision_sha"]
    for name, a in arms.items():
        if not a[identity].equals(ref[identity]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name in old:
            fields = ["k", "cols_sha", *predictions]
            if (not a[fields].equals(old[name][fields])
                    or not np.allclose(a.score, old[name].score, atol=2e-12, rtol=0)):
                raise ValueError(f"Changed predictions or selections for {name}")
        if name not in ("v1", "marginal_own", "full") and not a.k.equals(ref.k):
            raise ValueError(f"Wrong matched width for {name}")
        same = a.cols_sha.eq(v10.cols_sha)
        exact = ["score", *predictions]
        if not a.loc[same, exact].equals(v10.loc[same, exact]):
            raise ValueError(f"Identical supports with different results for {name} and V10")
        a["select_ms"] = (a.select_ms1 + a.select_ms2) / 2
        a["total_ms"] = (a.total_ms1 + a.total_ms2) / 2
        a["joint"] = eligible(a, full) & time_ratio(a, full).lt(1)
    validate_counts(v10, ref.cols_sha, arms["unadjusted"].cols_sha, v10.cols_sha)
    return {a: arms[a] for a in METHODS}


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in groups(arms["full"]):
        part = {name: a.loc[ids] for name, a in arms.items()}
        full, v10 = part["full"], part["v10"]
        for name, a in part.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            saved = (full.score - a.score)[a.k.lt(a.p) & ratio.lt(1)]
            counts = {field: a[field].sum() for field in COUNTS} if name == "v10" else {}
            methods.append(dict(scope=scope, method=name, comparator="full",
                                sum_select_ms=a.select_ms.sum(), sum_total_ms=a.total_ms.sum(),
                                reduced_score_ok=ok.sum(), balanced=a.joint.groupby(a.dataset).mean().mean(),
                                **counts, **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_loss_{t}": saved.le(t+EPS).sum() for t in TOLERANCES},
                                **{f"joint_save_{p}": (ok & ratio.lt(1-p/100)).sum() for p in (5, 10, 20)},
                                **paired(a, full, full)))
            if name != "v10":
                pairs.append(dict(scope=scope, method="v10", comparator=name,
                                  **compare_support(v10, a), **paired(v10, a, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    v10 = arms["v10"]
    out = dict(v10[META + ["n_train", "n_test"]].items())
    for name, rows in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name == "v10" else ()):
            out[f"{col}_{name}"] = rows[col]
        if name != "v10":
            suffix = f"v10_vs_{name}"
            out[f"changed_{suffix}"] = v10.cols_sha.ne(rows.cols_sha)
            out[f"score_delta_{suffix}"] = v10.score - rows.score
            out[f"selection_ratio_{suffix}"] = v10.select_ms / rows.select_ms.replace(0, np.nan)
            out[f"time_ratio_{suffix}"] = v10.total_ms / rows.total_ms
            out[f"faster_{suffix}"] = time_ratio(v10, rows).lt(1)
            out[f"slower_{suffix}"] = time_ratio(rows, v10).lt(1)
    return pd.DataFrame(out)


def datasets(delta):
    for key, g in delta.groupby(BY_DATA):
        for name in previous.METHODS:
            diff = g["score_delta_v10_vs_" + name]
            yield dict(zip(BY_DATA, key), comparator=name, n=len(g), adaptive=g.adaptive_v10.sum(),
                       swaps=g.exchanged_v10.sum(), changed=g["changed_v10_vs_" + name].sum(),
                       v10_k=g.k_v10.mean(), other_k=g["k_" + name].mean(),
                       v10_score=g.score_v10.mean(), other_score=g["score_" + name].mean(),
                       score_delta=diff.mean(), wins=diff.gt(EPS).sum(), ties=diff.abs().le(EPS).sum(),
                       losses=diff.lt(-EPS).sum(), v10_joint=g.joint_v10.sum(), other_joint=g["joint_" + name].sum(),
                       faster=g["faster_v10_vs_" + name].sum(), slower=g["slower_v10_vs_" + name].sum(),
                       v10_select_ms=g.select_ms_v10.sum(), other_select_ms=g["select_ms_" + name].sum(),
                       v10_total_ms=g.total_ms_v10.sum(), other_total_ms=g["total_ms_" + name].sum(),
                       median_time_ratio=g["time_ratio_v10_vs_" + name].median())


def ranking_frame(arms):
    # V9's shared bootstrap computes differences against the arm under the "v9" key.
    # Give it V10 in that slot and restore both identifiers before exporting.
    rename = {"v10": "v9", "v9": "prior_v9"}
    mapped = {rename.get(a, a): g for a, g in arms.items()}
    data = pd.DataFrame(rankings(mapped)).rename(columns={"v9_minus_other": "v10_minus_other"})
    data["method"] = data.method.replace({v: k for k, v in rename.items()})
    for name, a in arms.items():
        if name == "full":
            continue
        r = data[data.scope.eq("all") & data.minimum_saving.eq(0) & data.method.eq(name)].iloc[0]
        diff = (arms["v10"].joint.astype(int) - a.joint.astype(int)).groupby(a.dataset).mean().mean()
        if r.joint != a.joint.sum() or abs(diff-r.v10_minus_other) > EPS:
            raise ValueError("Inconsistent ranking identifiers or joint counts")
    return data


def ranking_text(data):
    lines = ["# 达标率对计权方式和省时要求的敏感性", "",
             "每种方法都必须实际删列，测试得分相对全特征模型最多下降 0.02。省时要求分别检查两轮。"
             "按配置达标数排序，同数时按数据集名称等权的达标率排序。名称等权先在每个名称内平均，再跨名称平均。"
             "每次去掉一个名称及其全部配置，最后一列为在剩余名称等权时排名第一的次数，含并列。", "",
             "括号内为按名称配对、有放回重抽样 10,000 次后差值的第 2.5 和 97.5 百分位。"
             "同一来源可有多个名称。此项仅衡量结果随数据构成的变动，未模拟计时波动或校正多方法比较。", ""]
    scopes = {"all": "全部", "wide": "超过 2,048 列", "extra": "补充", "classification": "分类", "regression": "回归"}
    for (scope, saving), group in data.groupby(["scope", "minimum_saving"], sort=False):
        n, d = group.cases.iloc[0], group.datasets.iloc[0]
        lines.extend([f"## {scopes[scope]}，两轮均省时超过 {saving:.0%}", ""])
        order = group.sort_values(["joint", "balanced"], ascending=False)
        table(lines, ["方法", f"达标 / {n}", "名称等权", "等权 V10 减该方法（百分点）", f"去一后最高 / {d}"], (
            [METHODS[r.method], r.joint, f"{r.balanced:.1%}",
             "—" if r.method == "v10" else f"{100*r.v10_minus_other:+.2f} ({100*r.low:+.2f}, {100*r.high:+.2f})",
             r.best_after_omitting_one] for r in order.itertuples()))
    return "\n".join([*lines, "[排序数据](ranking.csv)", ""])


def split_effects(delta):
    for name in previous.METHODS:
        changed = delta["changed_v10_vs_" + name]
        for label, g in (("相同", delta[~changed]), ("不同", delta[changed])):
            if g.empty:
                continue
            a, b = g.joint_v10, g["joint_" + name]
            yield [METHODS[name], label, len(g), wtl(g["score_delta_v10_vs_" + name]),
                   a.sum(), b.sum(), f"{(a & ~b).sum()} / {(~a & b).sum()}",
                   f"{(g.select_ms_v10 - g['select_ms_' + name]).sum():+.3f}",
                   f"{(g.total_ms_v10 - g['total_ms_' + name]).sum():+.3f}",
                   f"{g['time_ratio_v10_vs_' + name].median():.4f}"]


def path_name(probed, adaptive):
    return "合成同伴" if adaptive else ("回退 V6" if probed else "未探测")


def activity(delta):
    for title, sub in (("全部", delta), ("主实验", delta[delta.panel.eq("main")]),
                       ("补充", delta[delta.panel.ne("main")]), ("超过 2,048 列", delta[delta.p.gt(2048)])):
        keys = [sub.probed_v10, sub.adaptive_v10, sub.exchanged_v10.gt(0)]
        for (probed, adaptive, changed), g in sub.groupby(keys):
            yield [title, path_name(probed, adaptive), "是" if changed else "否", len(g),
                   g.screened_v10.sum(), g.updates_v10.sum(), g.exchanged_v10.sum(),
                   *(wtl(g["score_delta_v10_vs_" + b]) for b in ("v4", "unadjusted", "v9")),
                   *(f"{(g[col + '_v10'] - g[col + '_' + b]).sum():+.3f}"
                     for b in ("unadjusted", "v9") for col in ("select_ms", "total_ms"))]


def markdown(methods, pairs, delta):
    lines = ["# Single-peer V10 配对实验", "",
             "主实验 405 组，补充实验 21 组。部分配置共享输入和测试集。以下 V6 均指未校正版。"
             "V4、V6、V7、V8、V9、V10 分别计算列数并逐组核对一致。V1 和自主边际自行选宽。"
             "同宽边际、F 和随机直接取得 V4 的列数。随机每组抽一次，计时固定该子集。", "",
             "两轮独立进程各预热后计时三次，第二轮反转顺序。总耗时包含选列、取列、预处理、训练和预测。"
             "每轮先取中位数，再取两轮均值。保留比例、毫秒数和配对耗时比取配置中位数。合计按每组执行一次求和。", "",
             "三项达标要求实际删列、得分相对全特征最多降低 0.02 个指标单位、两轮均快于全特征。"
             "名称等权先在数据集名称内平均达标率，再跨名称平均。光谱和高维组与主表有重叠。"
             "得分差绝对值至多 10⁻¹² 计平。", "", "[计权、重抽样与排序](ranking.md) · [逐数据集对照](datasets.csv)", ""]
    for scope, title in SECTORS.items():
        rows = methods[methods.scope.eq(scope)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "选列合计 s", "总计 s", "总耗时 / 全特征",
                      "删列且保分", "达标", "名称等权", "达标且省时 >10%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok, r.joint_full, f"{r.balanced:.1%}", r.joint_save_10]
            for r in rows.itertuples()))

    lines.extend(["## 改变得分损失上限", "", "各列为相对全特征的得分原值损失上限。仍需删列且两轮均更快。", ""])
    table(lines, ["方法", *(f"{t:g}" if np.isfinite(t) else "不限" for t in TOLERANCES)], (
        [METHODS[row.method], *(row[f"joint_loss_{t}"] for t in TOLERANCES)]
        for _, row in methods[methods.scope.eq("all") & methods.method.ne("full")].iterrows()))
    lines.extend(["## V10 相对各方法的变化", "",
                  "更快或更慢需两轮一致。时间比以 V10 为分子。仅一方达标均相对全特征判断。", ""])
    table(lines, ["范围", "对照", "同列数", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "分高且更快", "选列比", "总耗时比", "仅 V10 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.comparator], r.same_k, r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope == "all" or (r.scope in SECTORS and r.comparator in CORE)))

    lines.extend(["## 列集变化和计时差异", "",
                  "列集相同的配置已核对预测与分数，达标变化只来自计时。时间差为 V10 减对照后逐配置求和。", ""])
    table(lines, ["对照", "列集", "组数", "得分胜 / 平 / 负", "V10 达标", "对照达标", "仅 V10 / 仅对照",
                  "选列差 ms", "总耗时差 ms", "总耗时比中位数"], split_effects(delta))
    lines.extend(["## 条件更新与换列", "",
                  "是否换列以 V4 初选为准。外部候选数为筛选后进入候选表的列数。每轮确定一个保留列或换入列计一步。"
                  "各列数和步数在组内累加。"
                  "未形成合成同伴的组已逐组核对与 V6 同列集。耗时差为 V10 减对照后的合计，单位为毫秒。", ""])
    table(lines, ["范围", "路径", "换列", "组数", "外部候选", "步数", "换入", "对 V4 胜 / 平 / 负", "对 V6 胜 / 平 / 负",
                  "对 V9 胜 / 平 / 负", "对 V6 选列差", "对 V6 总耗时差", "对 V9 选列差", "对 V9 总耗时差"], activity(delta))
    totals = methods.set_index(["scope", "method"])
    trimmed = ("all/without-isolet", "all/without-isolet/without-cornell_polarity")
    lines.extend(["## 大任务影响", "", "前两列分别为逐轮总计，后两列为移除指定数据集后的平均合计，单位为秒。", ""])
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[r.method], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *(f"{totals.loc[(scope, r.method), 'sum_total_ms']/1000:.4f}" for scope in trimmed)]
        for r in methods[methods.scope.eq("all")].itertuples()))
    lines.extend(["## 各数据集结果", "",
                  "按来源、数据集和指标平均，得分差为 V10 减对照，含未换列的配置。胜平负和配对总耗时比均相对 V6。"
                  "[逐数据集对照](datasets.csv)列出所有方法的得分、胜平负、选列与总耗时合计、达标数。", ""])
    table(lines, ["来源", "数据集", "指标", "组数", "合成同伴", "换列", "V10", "全特征",
                  "对 V6 差", "对 V7 差", "对 V9 差", "对同宽边际差", "对自主边际差", "胜 / 平 / 负", "总耗时比"], (
        [f"{panel}/{cohort}", name, metric, len(g), g.adaptive_v10.sum(), g.exchanged_v10.gt(0).sum(),
         f"{g.score_v10.mean():.5f}", f"{g.score_full.mean():.5f}",
         *(f"{g['score_delta_v10_vs_' + b].mean():+.5f}" for b in CORE),
         wtl(g.score_delta_v10_vs_unadjusted), f"{g.time_ratio_v10_vs_unadjusted.median():.3f}"]
        for (panel, cohort, name, metric), g in delta.groupby(BY_DATA)))
    lines.extend(["[逐组变化](changes.csv) · [方法与分组](methods.csv) · [配对差异](comparison.csv) · "
                  "[配对记录](paired.csv) · [计时明细](raw-timings.csv.gz) · [实验协议](protocol.json)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    ranking = ranking_frame(arms)
    for name, frame in (("methods", methods), ("comparison", pairs), ("ranking", ranking),
                        ("datasets", pd.DataFrame(datasets(delta)))):
        frame.to_csv(folder / f"{name}.csv", index=False)
    delta.to_csv(folder / "changes.csv")
    (folder / "summary.md").write_text(markdown(methods, pairs, delta), encoding="utf8")
    (folder / "ranking.md").write_text(ranking_text(ranking), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
