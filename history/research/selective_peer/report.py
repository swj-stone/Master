"""Paired end-to-end and score comparisons for the selective peer benchmark."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.peer_validation.report import EPS, compare, time_ratio


METHODS = {
    "v2": "Single-peer V2",
    "v1": "Single-peer V1",
    "unpruned": "V2 不剪枝",
    "marginal_fixed": "同宽边际",
    "marginal_own": "自主边际",
    "F_v2": "同宽 F",
    "random_v2": "同宽随机",
    "full": "全特征",
}
PANELS = {"main": 405, "transfer": 12, "new_holdout": 9}
SECTIONS = {
    "main": "主实验",
    "main/p>2048": "主实验中超过 2,048 列的配置",
    "transfer": "原四个补充数据集",
    "new_holdout": "后续三个留出任务",
}


def load_arms(path):
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {arm: rows.set_index("case_id").sort_index() for arm, rows in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one measurement pair per method and configuration")
    v2 = arms["v2"]
    if v2.panel.value_counts().to_dict() != PANELS:
        raise ValueError("Expected 405 main, 12 transfer and nine holdout configurations")
    values = data[["score", "select_ms1", "select_ms2", "total_ms1", "total_ms2"]]
    if not np.isfinite(values.to_numpy()).all() or (values[["total_ms1", "total_ms2"]] <= 0).any().any():
        raise ValueError("Each score and clock must be finite and total times must be positive")
    identity = ["panel", "cohort", "dataset", "fold", "seed", "p", "task", "metric",
                "train_sha", "target_sha", "test_sha", "truth_sha"]
    for name, rows in arms.items():
        if not rows[identity].equals(v2[identity]):
            raise ValueError(f"Unpaired input or task for {name}")
        if name not in ("v1", "full") and not rows.k.equals(v2.k):
            raise ValueError(f"Width differs from V2 for {name}")
    exact = ["cols_sha", "pred_sha", "decision_sha", "score"]
    if not arms["unpruned"][exact].equals(v2[exact]):
        raise ValueError("Selective and complete evaluations differ")
    if not arms["marginal_fixed"][exact].equals(arms["marginal_own"][exact]):
        raise ValueError("The marginal arms must differ only in how they obtain the width")
    for field in ("evaluated", "positive"):
        v2[field] = pd.to_numeric(v2[field], errors="raise")
        if not v2[field].between(0, v2.p).all():
            raise ValueError(f"Invalid column count for {field}")
    return arms


def scopes(full):
    for panel in PANELS:
        rows = full.loc[full.panel.eq(panel)]
        yield panel, rows.index
        for field in ("task", "metric", "cohort"):
            for value, group in rows.groupby(field):
                yield f"{panel}/{field}/{value}", group.index
        # A dataset name can appear under several distinct splits and metrics.
        for (cohort, dataset), group in rows.groupby(["cohort", "dataset"]):
            yield f"{panel}/dataset/{cohort}/{dataset}", group.index
    main = full.loc[full.panel.eq("main")]
    yield "main/p>32", main.index[main.p.gt(32)]
    yield "main/wide-regression", main.index[main.p.gt(32) & main.task.eq("regression")]
    for label, mask in (
        ("p<=32", main.p.le(32)), ("33-128", main.p.between(33, 128)),
        ("129-512", main.p.between(129, 512)), ("513-2048", main.p.between(513, 2048)),
        ("p>2048", main.p.gt(2048)),
    ):
        yield f"main/{label}", main.index[mask]


def eligible(method, full):
    return method.k.lt(method.p) & (full.score - method.score).le(0.02 + EPS)


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in scopes(arms["full"]):
        sample = {name: values.loc[ids] for name, values in arms.items()}
        full, v2 = sample["full"], sample["v2"]
        paired_success = eligible(v2, full) & time_ratio(v2, full).lt(1)
        for name in METHODS:
            method = sample[name]
            result = compare(method, full, full)
            ok = eligible(method, full)
            ratio = time_ratio(method, full)
            for clock in ("select", "total"):
                values = method[[f"{clock}_ms1", f"{clock}_ms2"]].mean(axis=1)
                result[f"sum_{clock}_ms"] = values.sum()
            result["reduced_score_ok"] = int(ok.sum())
            for percent in (5, 10, 20):
                result[f"joint_save_{percent}"] = int((ok & ratio.lt(1 - percent / 100)).sum())
            methods.append(dict(scope=scope, method=name, comparator="full", **result))
            if name == "v2":
                continue
            other_success = ok & ratio.lt(1)
            pairs.append(dict(scope=scope, method="v2", comparator=name,
                              joint_v2_only=int((paired_success & ~other_success).sum()),
                              joint_other_only=int((other_success & ~paired_success).sum()),
                              **compare(v2, method, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    v1, v2, full = arms["v1"], arms["v2"], arms["full"]
    result = v2[["panel", "cohort", "dataset", "fold", "seed", "task", "metric",
                 "p", "evaluated", "positive"]].copy()
    result["evaluated_fraction"] = v2.evaluated / v2.p
    result["same_support"] = v1.cols_sha.eq(v2.cols_sha)
    for name in ("v1", "v2"):
        method = arms[name]
        result[f"k_{name}"] = method.k
        result[f"score_{name}"] = method.score
        result[f"joint_{name}"] = eligible(method, full) & time_ratio(method, full).lt(1)
    result["score_full"] = full.score
    result["score_delta"] = v2.score - v1.score
    for name in ("v1", "unpruned", "marginal_own", "full"):
        result[f"time_ratio_{name}"] = time_ratio(v2, arms[name])
        if name != "full":
            result[f"selection_ratio_{name}"] = time_ratio(v2, arms[name], "select")
    return result


def table(lines, columns, rows):
    lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    for row in rows:
        lines.append("| " + " | ".join(str(x).replace("|", r"\|") for x in row) + " |")
    lines.append("")


def dataset_rows(delta):
    for (_, dataset, metric), group in delta.groupby(["cohort", "dataset", "metric"]):
        yield [dataset, metric, len(group), f"{group.k_v1.median():g} → {group.k_v2.median():g}",
               f"{group.score_v1.median():.5f}", f"{group.score_v2.median():.5f}",
               f"{group.score_delta.median():+.5f}", f"{group.time_ratio_v1.median():.3f}",
               f"{group.joint_v1.sum()} → {group.joint_v2.sum()}"]


def width_effects(main):
    diff = main.k_v2 - main.k_v1
    for label, mask in (("减少", diff.lt(0)), ("相同", diff.eq(0)), ("增加", diff.gt(0))):
        group = main.loc[mask]
        if group.empty:
            continue
        change = group.score_delta
        yield [label, len(group), int(group.same_support.sum()), int(change.gt(EPS).sum()),
               int(change.abs().le(EPS).sum()), int(change.lt(-EPS).sum()),
               f"{group.time_ratio_v1.median():.3f}"]


def timing_sensitivity(arms):
    """Remove the largest dataset-level contributions to the observed time saving."""
    main = arms["v2"].panel.eq("main")
    labels = arms["v2"].loc[main, "dataset"]
    times = {key: arm.loc[main, ["total_ms1", "total_ms2"]] for key, arm in arms.items()}
    saved = (times["v1"] - times["v2"]).mean(axis=1).groupby(labels).sum()
    leaders = saved[saved.gt(0)].nlargest(2).index
    for count in range(len(leaders) + 1):
        keep = ~labels.isin(leaders[:count])
        diff = (times["v2"] - times["v1"]).loc[keep].sum()
        yield ["、".join(leaders[:count]) or "无", int(keep.sum()),
               *(f"{times[k].loc[keep].sum().mean()/1000:.4f}" for k in ("v1", "v2", "unpruned")),
               *(f"{value:+.1f}" for value in diff)]


def markdown(methods, pairs, delta, arms):
    scope_ids = dict(scopes(delta))
    lines = [
        "# Single-peer V2 配对实验", "",
        "V2 与不剪枝的 V2 在全部 426 个配置的选列、预测、决策值及得分一致。不剪枝版本在宽表删列时对所有列计算同一组 8 个抽样同伴的投票。V1 根据同伴得分选宽，V2 和自主边际法各自根据边际增益选宽。同宽边际、F 和随机直接获得 V2 的列数。两个边际对照选出的列和预测完全一致。", "",
        "每个配置的每种方法在两个进程中各预热一次、计时三次。时间覆盖选列、取列、预处理、拟合和预测。每个进程取三次的中位数，再对两进程取平均。毫秒列报告配置中位数，合计秒数表示按上述计时每个配置执行一次的总和，不含预热和重复。", "",
        "时间比先对同一配置取两个进程中较大的比值，再对配置取中位数。小于 1 表示分子方法更快。单次总和更受大任务影响，两种统计口径可能方向不同。", "",
        "三项达标要求至少删一列、得分相对全特征下降不超过 0.02 个指标单位，且两个进程都快于全特征。全留计为失败。敏感性列把时间要求提高到两个进程均节省超过指定百分比。重复种子可能共用测试集，计数单位为配置。", "",
    ]
    for key, title in SECTIONS.items():
        rows = methods.loc[methods.scope.eq(key)]
        group = pairs.loc[pairs.scope.eq(key)]
        lines.extend([f"## {title}（{rows.n.iloc[0]} 组）", ""])
        table(lines, ["方法", "保留比例", "选列 ms", "总耗时 ms", "合计 s", "总耗时 / 全特征",
                      "删列且保分", "三项达标", ">5%", ">10%", ">20%"], (
            [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.median_select_ms:.3f}",
             f"{r.median_total_ms:.3f}", f"{r.sum_total_ms / 1000:.3f}",
             f"{r.median_time_ratio:.3f}", r.reduced_score_ok,
             r.joint_full, r.joint_save_5, r.joint_save_10, r.joint_save_20]
            for r in rows.itertuples()))
        lines.extend(["以下各项均以 V2 为比较主体。胜、平、负按测试得分计算，绝对差不超过 10⁻¹² 计平。更快与更慢均要求两个进程方向一致。", ""])
        table(lines, ["对照", "胜 / 平 / 负", "提高 / 降低至少 0.02", "更快", "更慢",
                      "得分更高且更快", "V2 总耗时 / 对照"], (
            [METHODS[r.comparator], f"{r.score_wins} / {r.score_ties} / {r.score_losses}",
             f"{r.gain_002} / {r.loss_002}", r.faster, r.slower_both, r.higher_faster,
             f"{r.median_time_ratio:.3f}"] for r in group.itertuples()))
        if key == "main":
            lines.extend(["### 总耗时对个别数据集的敏感性", "",
                          "按数据集汇总 V1 减 V2 的总耗时，依次排除节省最多的两个数据集。最后两列分别计算每轮 V2 减 V1 的总耗时，负值表示 V2 更快。这是观察结果后做的检查，主实验仍包含全部配置。", ""])
            table(lines, ["排除数据集", "剩余组数", "V1 合计 s", "V2 合计 s", "V2 不剪枝合计 s",
                          "第一轮差值 ms", "第二轮差值 ms"], timing_sensitivity(arms))
            lines.extend(["### 区分选宽与同伴投票的影响", "",
                          "下表按 V2 相对 V1 的列数变化分组。若列数改变，得分变化也可能来自保留更多或更少的列。评估投票本身，应比较上表的同宽边际法。评估筛选本身，应比较不剪枝的 V2。", ""])
            table(lines, ["V2 列数", "组数", "选列完全相同", "胜", "平", "负", "V2 总耗时 / V1"],
                  width_effects(delta.loc[scope_ids[key]]))
            lines.extend(["### 主实验各指标的精度代价", "",
                          "按指标分别计算全特征得分减去选列后的得分。正值表示损失，负值表示改善。BA 为平衡准确率。", ""])
            table(lines, ["指标", "组数", "V1 中位损失", "V2 中位损失", "V2 损失第 90 百分位"],
                  ([metric, len(g), f"{(g.score_full-g.score_v1).median():+.5f}",
                    f"{(g.score_full-g.score_v2).median():+.5f}",
                    f"{(g.score_full-g.score_v2).quantile(.90):+.5f}"]
                   for metric, g in delta.loc[scope_ids[key]].groupby("metric")))
        else:
            lines.extend(["按数据集列出列数与得分中位数。得分差先在同一配置上计算 V2 减 V1，再取中位数。", ""])
            table(lines, ["数据集", "指标", "组数", "列数 V1 → V2", "V1 得分", "V2 得分",
                          "配对得分差", "总耗时 V2 / V1", "达标 V1 → V2"],
                  dataset_rows(delta.loc[scope_ids[key]]))

    lines.extend(["## 主实验中同伴计算的实际开销", "",
                  "待算比例为实际评估同伴的列数除以输入列数，仅对删列配置取中位数。时间比包含各档所有配置。", ""])
    width_rows = []
    for level in ("p<=32", "33-128", "129-512", "513-2048", "p>2048"):
        scope = "main/" + level
        row = pairs.loc[pairs.scope.eq(scope) & pairs.comparator.eq("unpruned")].iloc[0]
        group = delta.loc[scope_ids[scope]]
        fraction = group.loc[group.k_v2.lt(group.p), "evaluated_fraction"].median()
        width_rows.append([level, len(group), f"{fraction:.2%}", f"{row.median_selection_ratio:.3f}",
                           f"{row.median_time_ratio:.3f}", row.faster, row.slower_both])
    table(lines, ["特征数", "配置数", "待算比例", "V2 选列 / 完整投票", "V2 总耗时 / 完整投票",
                  "更快", "更慢"], width_rows)

    lines.extend(["## V2 相对于 V1 的较大得分变化", "",
                  "逐项列出绝对变化至少 0.02 的配置。得分差为 V2 减 V1，时间比为 V2 除以 V1。完整配置见 [changes.csv](changes.csv)。", ""])
    selected = delta.loc[delta.score_delta.abs().ge(0.02 - EPS)]
    if selected.empty:
        lines.extend(["没有配置达到该幅度。", ""])
    else:
        table(lines, ["配置", "数据集", "种子", "指标", "列数 V1 → V2", "V1", "V2", "得分差", "总耗时比"], (
            [r.Index, r.dataset, r.seed, r.metric, f"{r.k_v1} → {r.k_v2}", f"{r.score_v1:.5f}",
             f"{r.score_v2:.5f}", f"{r.score_delta:+.5f}", f"{r.time_ratio_v1:.3f}"]
            for r in selected.itertuples()))
    lines.extend(["[各方法相对全特征](methods.csv) · [V2 直接对比](comparison.csv) · [配对测量](paired.csv)", ""])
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
