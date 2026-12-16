"""Paired V8 results, with validation coverage and the cost of rejected exchanges."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.adaptive_peer.report import META, compare_support
from research.bounded_peer.report import paired
from research.fused_peer.report import groups
from research.innovation_peer.report import METHODS as PRIOR
from research.peer_validation.report import EPS, time_ratio
from research.residual_peer.report import CLOCKS, SECTORS
from research.residual_peer.stability import wtl
from research.selective_peer.report import PANELS, eligible, table


METHODS = {"v8": "Single-peer V8", **{k: v for k, v in PRIOR.items() if k != "v6"}}
COUNTS = ("proposed", "checked", "accepted", "rejected", "n_validation")
PAIRS = [(a, b) for a in ("v8", "unadjusted") for b in METHODS if b != a]
CONTROLS = ("unadjusted", "v4", "marginal_fixed", "v7")


def validate_counts(rows, base, proposal, chosen):
    for field in COUNTS:
        x = pd.to_numeric(rows[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V8 counter {field}")
        rows[field] = x.astype(int)
    enough = rows.n_train.ge(416)
    size = (rows.n_train - 384).clip(upper=384).where(enough, 0)
    if not (rows.proposed.le(np.minimum(rows.k, rows.p - rows.k))
            & rows.proposed.gt(0).eq(enough & base.ne(proposal))
            & rows.checked.eq(rows.proposed) & rows.checked.eq(rows.accepted + rows.rejected)
            & (rows.n_validation.eq(size) | (rows.checked.eq(0) & rows.n_validation.eq(0)))
            & rows.accepted.eq(0).eq(chosen.eq(base))
            & (rows.rejected.eq(0) & (enough | base.eq(proposal))).eq(chosen.eq(proposal))).all():
        raise ValueError("Inconsistent V8 counts or support hashes")


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: df.set_index("case_id").sort_index() for name, df in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one paired observation per method and configuration")
    ref, full, v8 = arms["v4"], arms["full"], arms["v8"]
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
        same = rows.cols_sha.eq(v8.cols_sha)
        exact = ["score", "pred_sha", "decision_sha"]
        if not rows.loc[same, exact].equals(v8.loc[same, exact]):
            raise ValueError(f"V8 and {name} disagree on identical supports")
        rows["select_ms"] = (rows.select_ms1 + rows.select_ms2) / 2
        rows["total_ms"] = (rows.total_ms1 + rows.total_ms2) / 2
        rows["joint"] = eligible(rows, full) & time_ratio(rows, full).lt(1)

    validate_counts(v8, ref.cols_sha, arms["unadjusted"].cols_sha, v8.cols_sha)
    return {name: arms[name] for name in METHODS}


def stages(changed, n_train, checked):
    yield "V6 无提议", ~changed
    yield "行不足而跳过", changed & n_train.lt(416)
    yield "实际复核", checked.gt(0)


def summarize(arms, subsets=None):
    methods, pairs = [], []
    for scope, ids in (groups(arms["full"]) if subsets is None else subsets):
        rows = {name: df.loc[ids] for name, df in arms.items()}
        full = rows["full"]
        for name, a in rows.items():
            ratio, ok = time_ratio(a, full), eligible(a, full)
            counts = {key: int(a[key].sum()) for key in COUNTS} if name == "v8" else {}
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
    out = dict(arms["full"][META + ["n_train", "n_test"]].items())
    for name, rows in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name == "v8" else ()):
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


def coverage(delta):
    paths = list(stages(delta.changed_unadjusted_vs_v4, delta.n_train, delta.checked_v8))
    for scope in ("all", "main", "extra", "all/p>2048"):
        mask = {"all": delta.p.gt(0), "main": delta.panel.eq("main"),
                "extra": delta.panel.ne("main"), "all/p>2048": delta.p.gt(2048)}[scope]
        for label, step in paths:
            g = delta[mask & step]
            yield [SECTORS[scope], label, len(g), g.proposed_v8.sum(), g.checked_v8.sum(),
                   g.accepted_v8.sum(), g.rejected_v8.sum(), g.accepted_v8.gt(0).sum(),
                   wtl(g.score_delta_v8_vs_unadjusted), wtl(g.score_delta_v8_vs_v4),
                   f"{(g.select_ms_v8 - g.select_ms_unadjusted).sum():+.3f}",
                   f"{(g.total_ms_v8 - g.total_ms_unadjusted).sum():+.3f}"]


def validation_outcomes(lines, checked, before, after, difference):
    """Separate lost gains from recovered losses, excluding automatic fallbacks."""
    lines.extend(["## 复核后保留了哪些收益", "",
                  "仅统计实际复核的配置。按 V6 相对 V4 的测试得分分组，再比较 V8。"
                  "这是事后诊断，测试得分未参与复核。差值的绝对值不超过 10⁻¹² 计平。", ""])
    table(lines, ["V6 对 V4", "次数", "V8 对 V4 胜 / 平 / 负", "V8 对 V6 胜 / 平 / 负"], (
        [label, mask.sum(), wtl(after[mask]), wtl(difference[mask])]
        for label, group in (("胜", before.gt(EPS)), ("平", before.abs().le(EPS)), ("负", before.lt(-EPS)))
        for mask in [checked.gt(0) & group]))


def dataset_rows(delta):
    for (panel, cohort, name, metric), g in delta.groupby(["panel", "cohort", "dataset", "metric"]):
        yield [f"{panel}/{cohort}", name, metric, len(g), g.checked_v8.gt(0).sum(), g.accepted_v8.gt(0).sum(),
               f"{g.score_v8.mean():.5f}", f"{g.score_full.mean():.5f}",
               *(f"{g['score_delta_v8_vs_' + b].mean():+.5f}" for b in CONTROLS),
               wtl(g.score_delta_v8_vs_unadjusted), f"{g.time_ratio_v8_vs_unadjusted.median():.3f}"]


def markdown(methods, pairs, delta):
    lines = ["# Single-peer V8 配对实验", "",
             "计数单位为配置，部分配置共用测试集。V8 复核 V6 未校正版相对 V4 的换列提议。"
             "下文 V6 均指未校正版。V4、V6、V7、V8 各自计算列数并逐组核对一致。"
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

    lines.extend(["## 同一配置上的得分和耗时", "",
                  "时间比以本行前者为分子。仅前者达标和仅对照达标均相对全特征模型判断。", ""])
    table(lines, ["范围", "方法", "对照", "同列集", "得分胜 / 平 / 负", "增 / 降至少 0.02", "更快", "更慢",
                  "分高且更快", "选列比", "总耗时比", "仅前者 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.method], METHODS[r.comparator], r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator != "full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope == "all" or
        (r.scope in SECTORS and r.method == "v8" and r.comparator in CONTROLS)))

    lines.extend(["## 换列复核的覆盖和代价", "",
                  "三个执行路径在每个范围内互斥。先按独立 V6 与 V4 列集相同划出无提议组。"
                  "列集不同且训练样本少于 416 行时，V8 直接返回 V4，跳过生成提议。其余组复核全部提议。"
                  "提议、复核、接受和拒绝只统计 V8 实际处理的列对。"
                  "换列组数以 V4 初选为参照。得分胜平负以 V8 为准，时间差为 V8 减 V6 的合计值。"
                  "行不足时相对 V6 的得分变化来自回退。", ""])
    table(lines, ["范围", "路径", "组数", "提议", "复核", "接受", "拒绝", "换列组数", "对 V6 胜 / 平 / 负",
                  "对 V4 胜 / 平 / 负", "选列差 ms", "总耗时差 ms"], coverage(delta))
    validation_outcomes(lines, delta.checked_v8, delta.score_delta_unadjusted_vs_v4,
                        delta.score_delta_v8_vs_v4, delta.score_delta_v8_vs_unadjusted)
    lines.extend(["## 达标变化来自哪些配置", "",
                  "以 V6 未校正为对照。列集相同的配置已核对预测与得分，达标差异只来自计时。"
                  "最后两行按是否实际复核划分，和前两行的列集分组有重叠。", ""])
    changed = delta.changed_v8_vs_unadjusted
    table(lines, ["范围", "组数", "V8 达标", "V6 达标", "仅 V8", "仅 V6", "总耗时比中位数"], (
        [label, len(g), g.joint_v8.sum(), g.joint_unadjusted.sum(),
         (g.joint_v8 & ~g.joint_unadjusted).sum(), (~g.joint_v8 & g.joint_unadjusted).sum(),
         f"{g.time_ratio_v8_vs_unadjusted.median():.4f}"]
        for label, g in (("列集相同", delta[~changed]), ("列集不同", delta[changed]),
                         ("实际复核", delta[delta.checked_v8.gt(0)]),
                         ("未复核", delta[delta.checked_v8.eq(0)]))))
    lines.extend(["## 逐轮计时和大任务影响", "",
                  "单位为秒。前两列分别合计各轮全部配置，后两列为排除指定数据集后的两轮平均合计。", ""])
    totals = methods.set_index(["scope", "method"])
    trimmed = ("all/without-isolet", "all/without-isolet/without-cornell_polarity")
    table(lines, ["方法", "第一轮", "第二轮", "去除 ISOLET", "再去除 Cornell Polarity"], (
        [METHODS[r.method], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *(f"{totals.loc[(scope, r.method), 'sum_total_ms']/1000:.4f}" for scope in trimmed)]
        for r in methods[methods.scope.eq("all")].itertuples()))
    lines.extend(["## 各数据集结果", "",
                  "按来源、数据集和指标取平均得分。复核和换列以配置计。得分差为 V8 减各对照，包含未换列配置。"
                  "胜平负和总耗时比均比较 V8 与 V6。", ""])
    table(lines, ["来源", "数据集", "指标", "组数", "复核", "换列", "V8", "全特征", "对 V6 差", "对 V4 差",
                  "对同宽边际差", "对 V7 差", "胜 / 平 / 负", "总耗时比"], dataset_rows(delta))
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
