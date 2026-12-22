"""Collect all comparisons without joining unlike prediction units or timers."""

import math
import pandas as pd

from six_choices import LABELS, OUT
from plot_six import ORDER


def read(filename):
    return pd.read_csv(OUT / filename).set_index("method")


def table(data, definitions, methods=None, show_id=False):
    keys = list(definitions)
    rows = [
        "| 方法 | " + " | ".join(d[0] for d in definitions.values()) + " |",
        "|---|" + "---:|" * len(keys),
    ]
    if methods is None:
        methods = ORDER + ["full"]
    for m in methods:
        label = LABELS[m] + (" (" + m + ")" if show_id else "")
        if m == "bound":
            label = "**" + label + "**"
        cells = [label]
        for k, (_, places, sign) in definitions.items():
            v = data.at[m, k]
            if pd.isna(v):
                cells.append("—")
                continue
            cell = f"{v:.{places}f}"
            if sign and m != "full":
                other = data.loc[[q for q in methods if q != "full"], k] * sign
                if v * sign >= other.max() - 1e-12:
                    cell = "**" + cell + "**"
            cells.append(cell)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    data = read("macro.csv").loc[ORDER + ["full"]]
    syn = read("synthetic_summary.csv")
    for tag, prefix in (
        ("overall", "syn_"),
        ("independent", "independent_"),
        ("ar1", "correlated_"),
    ):
        block = syn[syn.design == tag].drop(columns="design")
        assert set(block.index) == set(ORDER) and not block.index.duplicated().any()
        data = data.join(block.add_prefix(prefix), validate="1:1")
    times = read("end_to_end_summary.csv")
    filt = read("end_to_end_filter_stage.csv")
    tools = read("selector_cost_summary.csv")
    data = data.join(
        times[["median_ms", "q25_ms", "q75_ms", "p95_ms"]].add_prefix("selection_")
    )
    data = data.join(filt[["median_ms"]].add_prefix("filter_scoring_"))
    data = data.join(tools[["median_us", "nonempty_masks_median"]].add_prefix("table_"))
    assert set(times.index) == set(tools.index) and set(times.index) | set(
        filt.index
    ) == set(ORDER)
    data["ranker_models"] = pd.Series(
        {"ridge_coef": 1, "extra_trees": 1, "mi": 0, "f_score": 0}
    )
    data.insert(0, "方法", data.index.map(LABELS))
    data.to_csv(OUT / "all_methods.csv", encoding="utf-8-sig")
    columns = [
        (
            "分类指标",
            "八个分类任务各占八分之一。AUC 与平均精度 AP 基于原始岭预测分数，多分类逐类对其余类后平均。精确率、召回率、F1 先对各类别等权，未预测出某类时该类精确率记 0。平衡准确率等于宏召回率。二分类决策阈值为 0.5，多分类取分数最高类。",
            {
                "auc": ("AUC ↑", 5, 1),
                "accuracy": ("准确率 ↑", 5, 1),
                "precision": ("精确率 ↑", 5, 1),
                "recall": ("召回率 ↑", 5, 1),
                "f1": ("宏 F1 ↑", 5, 1),
                "average_precision": ("AP ↑", 5, 1),
            },
        ),
        (
            "二分类正类表现",
            "仅在五个二分类任务上平均，正类按训练标签中较大的编码确定。Breast Cancer 的正类为良性，Fraud 的正类为欺诈。原始标签见 [逐折核验](prediction_checks.json)。Fraud 上新成对上界的准确率为 99.86%，欺诈召回率只有 23.86%，请结合类别分布解读。",
            {
                "positive_precision": ("正类精确率 ↑", 5, 1),
                "positive_recall": ("正类召回率 ↑", 5, 1),
                "positive_f1": ("正类 F1 ↑", 5, 1),
            },
        ),
        (
            "回归指标",
            "两个回归任务的误差单位不同，分别列出。R² 可做等权描述。RMSE 比与 MAE 比先除以同轮全部八组模型的误差再平均，小于 1 代表低于全部八组的误差。",
            {
                "abalone_rmse": ("Abalone RMSE ↓", 4, -1),
                "abalone_mae": ("MAE ↓", 4, -1),
                "abalone_r2": ("R² ↑", 5, 1),
                "diabetes_rmse": ("Diabetes RMSE ↓", 4, -1),
                "diabetes_mae": ("MAE ↓", 4, -1),
                "diabetes_r2": ("R² ↑", 5, 1),
                "r2": ("平均 R² ↑", 5, 1),
                "rmse_ratio": ("RMSE 比 ↓", 4, -1),
                "mae_ratio": ("MAE 比 ↓", 4, -1),
            },
        ),
        (
            "预测与特征个数的权衡",
            "每个删除决定使用同一份已评分记录里的所有剩余子集。固定 HV 对发现集选定的前沿在测试集上评分。固定损失等于未删时的固定 HV 减删后的固定 HV，可能为负。可达损失回看测试集全部子集，发现损失只用发现集。IGD+ 以测试集所有非支配目标点为共同参照，计算到固定前沿的平均单向距离。两项测试集回看指标只做评价。组数始终除以八，效用截断到 0 至 1，HV 参考点为 (1.1, 1.1)。",
            {
                "fixed_hv": ("固定 HV ↑", 6, 1),
                "realized": ("固定损失 ↓", 6, -1),
                "diagnostic": ("可达损失 ↓", 6, -1),
                "discovery": ("发现损失 ↓", 6, -1),
                "igd_plus": ("IGD+ ↓", 6, -1),
                "front_size": ("前沿点数", 3, 0),
            },
        ),
        (
            "稳定性与删除风险",
            "保留与删除 Jaccard 按原始名称比较每个任务的十对不同轮次，对并列选择取笛卡尔积平均。上游八组面板也会变化，面板 Jaccard 为 0.80259。前沿相同指发现集的代表子集完全相同。发现无损允许代表子集不同。越界率为保留全部六组的测试效用相对八组下降超过分类 0.005 或回归 0.01 的比例。所有比例按 0 至 1 显示。",
            {
                "jaccard": ("保留 Jaccard ↑", 5, 1),
                "removed_jaccard": ("删除 Jaccard ↑", 5, 1),
                "identical": ("前沿相同 ↑", 5, 1),
                "zero_loss": ("发现无损 ↑", 5, 1),
                "utility_breach": ("越界率 ↓", 5, -1),
                "ties": ("平均并列数", 2, 0),
            },
        ),
        (
            "合成实验的特征恢复",
            "线性回归中有六个非零系数、两个零系数。自变量独立及相关系数按列间距以 0.7 的幂衰减的两种设计各 30 个种子，拟合和发现集各 512 行。选定数与真实信号数都等于六，故保留特征的精确率、召回率和 F1 相同。删除 F1 衡量两个零系数的识别，全对率要求两者都删对。带相关性的零系数特征可能具有边际预测能力。结果只适用于这两种设计。",
            {
                "syn_f1": ("保留 P / R / F1 ↑", 5, 1),
                "syn_deletion_f1": ("删除 F1 ↑", 5, 1),
                "syn_exact_recovery": ("全对率 ↑", 5, 1),
                "independent_exact_recovery": ("独立全对率 ↑", 5, 1),
                "correlated_exact_recovery": ("相关全对率 ↑", 5, 1),
            },
        ),
        (
            "合成实验的排序",
            "特征排序对照系数绝对值。删除对排序对照两个系数平方和，衡量信号幅度，在相关设计中不等同于重拟合后的效用损失。顺序选择法与四种拟合排序法的删除对代价使用两组名次分之和。常数序列的相关系数没有定义，只在有效种子上求平均。原 MinPI 仅 10/60 次可以排序，成对规则没有单特征名次。",
            {
                "syn_spearman": ("特征 ρ ↑", 5, 1),
                "syn_kendall_tau_b": ("特征 τ-b ↑", 5, 1),
                "syn_individual_valid": ("特征有效占比", 4, 0),
                "syn_pair_spearman": ("删除对 ρ ↑", 5, 1),
                "syn_pair_kendall_tau_b": ("删除对 τ-b ↑", 5, 1),
                "syn_pair_valid": ("对有效占比", 4, 0),
            },
        ),
        (
            "计算成本",
            "选择时间从预处理好的面板开始，独立计算所需岭回归子集并输出删除对。每折每法一次，表中为 50 折的中位数及第 95 百分位。查表耗时假设已经知道发现集分数，单位为微秒。拟合排序列单独记录四种特征打分方法的评分阶段，不含共用编码及末尾排序。三列用时有重叠或口径不同，不应相加。非空子集数只计做出删除决定所需的岭回归子集求解，完整前沿评价仍使用共同的 256 项记录。",
            {
                "table_nonempty_masks_median": ("非空子集数", 0, 0),
                "selection_median_ms": ("独立选择 ms", 4, 0),
                "selection_p95_ms": ("P95 ms", 4, 0),
                "table_median_us": ("查表后选择 μs", 3, 0),
                "filter_scoring_median_ms": ("拟合排序 ms", 4, 0),
            },
        ),
    ]
    ranks = data.loc[ORDER, ["方法"]].copy()
    for _, _, definitions in columns:
        for field, (_, _, sign) in definitions.items():
            if sign:
                values = sign * data.loc[ORDER, field]
                ranks[field] = values.map(
                    lambda v: (
                        1 + int((values > v + 1e-12).sum()) if pd.notna(v) else pd.NA
                    )
                ).astype("Int64")
    ranks.to_csv(OUT / "ranks.csv", encoding="utf-8-sig")
    assert list(
        ranks.loc[
            "bound",
            [
                "auc",
                "accuracy",
                "precision",
                "f1",
                "r2",
                "realized",
                "igd_plus",
                "jaccard",
            ],
        ]
    ) == [10, 6, 1, 4, 4, 2, 7, 14]
    long = [
        "# 八组保留六组，全部方法和指标",
        "",
        "在这 21 种删除方法中，新成对上界 C 的宏精确率最高，固定前沿测试损失第二，宏 F1 和平均 R² 都排第四，保留集合稳定性排第十四。只有强制删除两组时才适用这个排名。保留全部八组的宏 F1 为 0.72669，高于任一六组方法。",
        "",
        "[总览图](comparison.png) · [所有指标合表](all_methods.csv) · [逐指标名次](ranks.csv) · [逐任务](by_task.csv) · [逐折](folds.csv) · [逐指标胜负](contrasts.csv) · [原搜索与门控](history.md)",
        "",
        "## 如何解释结果",
        "",
        "- 成对上界的宏精确率只比岭系数高 0.000107，逐数据集比较为 3 胜 5 负。锚点无惩罚与锚点单阈值在这 50 轮选择了相同的六组，真实数据上的并列有直接原因。",
        f"- 单独做出一次删除决定，成对上界要解 255 个非空子集，耗时中位数 {times.at['bound', 'median_ms']:.2f} 毫秒。直接比较六组候选需要 28 个子集，耗时 {times.at['best6', 'median_ms']:.2f} 毫秒。这个差距只涉及选哪两组删除。若还需重建全部前沿，计算预算需另计。",
        "- 直接比较所有六组子集在发现集上的效用，只需 28 个模型就能决定保留谁。它的平均固定前沿测试损失为 0.000204，新成对上界为 0.000214。后者相对前者在 10 个任务上 2 胜、4 平、4 负。两者实际差距较小。",
        "- 原 MinPI 的对应损失为 0.006355。成对上界相对原 MinPI 在 7 个任务上降低了损失，在 8 个分类任务中的 6 个提高了宏 F1。旧版 11 法中 Shapley 的测试可达损失最低，扩展到 21 法后由 ExtraTrees 排序领先。这里的 ExtraTrees 用于排序，最终评价器仍为岭模型。",
        "- 合成任务中零阶规则的信号全对率为 70.00%，成对上界为 61.67%，岭系数为 73.33%。成对上界从独立设计的 80.00% 降至相关设计的 43.33%。一阶信息在这两种情形下作用不同。",
        "- 每种方法均在同一个八组面板内选择六组。面板由拟合分区初筛，先看过的数据集又用于本次扩展。每个指标按并列选择、同任务五轮、不同任务依次等权。比较的是样本均值，五轮训练数据重叠，微小名次差别不足以证明普遍优势。",
        "",
        "表中粗体数值标记六组方法中该列最优，按 10⁻¹² 容差处理并列。横线表示不适用。完整八组只作参照。",
    ]
    for i, (title, info, defs) in enumerate(columns):
        long.extend(
            [
                "",
                "## " + title,
                "",
                info,
                "",
                table(data, defs, ORDER if i >= 5 else None, show_id=i == 0),
            ]
        )
    long += [
        "",
        "## 依据与复现",
        "",
        "[补充方案](PROTOCOL.md) · [锁定选择](choices.json) · [各删除对的预测](predictions.csv) · [稳定性明细](stability.csv) · [合成设计和分组](synthetic.md) · [合成逐次明细](synthetic_seeds.csv) · [独立计时](end_to_end.md) · [查表计时](selector_cost.md) · [独立核验](verified.json)",
        "",
        "独立核验覆盖 1,100 条方法与轮次记录、220 条方法与数据集记录以及 22 行总表。另对二分类、多分类和回归各抽一轮，以增广最小二乘重拟合 87 个模型。此前论文保留其原 11 法的范围。这里的额外结果属于事后比较。",
        "",
        "在 Icomp 目录下使用已有虚拟环境，依次运行以下命令。重新计时会随机器负载变化。",
        "",
        "\x60\x60\x60powershell",
        "$py = '..\\venv\\Scripts\\python.exe'",
    ]
    for name in (
        "extra_six",
        "six_choices",
        "score_six",
        "compare_six",
        "verify_six",
        "six_synthetic",
        "time_six",
        "measure_selection",
        "collect_tracks",
        "plot_six",
        "report_six",
    ):
        long.append("& $py -B code\\" + name + ".py")
    long.extend(["\x60\x60\x60", ""])
    (OUT / "README.md").write_text("\n".join(long), encoding="utf-8")
    check = pd.read_csv(OUT / "all_methods.csv").set_index("method")
    assert len(check) == 22 and all(
        math.isclose(check.at[m, "realized"], data.at[m, "realized"])
        for m in data.index
    )
    print("Combined", check.shape)


if __name__ == "__main__":
    main()
