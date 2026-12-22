"""Rebuild the historical summary from archived tables without rerunning experiments."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1] / "analysis"
OUT = BASE / "all_metrics"
KEY = ["track", "dataset", "fold", "replicate", "alpha"]
ORIGINAL = {"abalone", "spambase", "isolet", "madelon", "gisette", "credit_card_fraud"}
EXTRA = {"wine", "digits", "breast_cancer", "diabetes"}
ELEVEN = (
    "minpi",
    "plain",
    "f_score",
    "mi",
    "ridge_coef",
    "extra_trees",
    "sfs",
    "anchor",
    "no_penalty",
    "single_quota",
    "max_drop",
)
SEVEN = ("plain", "paths", "minpi", "min_delta", "shapley", "random", "loo_auto")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    return pd.read_csv(BASE / (name + ".csv"))


def compare(result, reference, keys):
    """Compare by identity, independent of row and column order."""
    a = result.set_index(keys).sort_index()
    b = reference.set_index(keys).sort_index()
    check(a.index.is_unique and b.index.is_unique, f"duplicate keys {keys}")
    pd.testing.assert_frame_equal(
        a[b.columns], b, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12
    )


def merged(task, macro):
    return pd.concat([task, macro.assign(dataset="ALL")], ignore_index=True)


def comparison():
    data = read("comparison/runs")
    ids = ["cohort", "dataset", "method"]
    check(
        set(data.method) == set(ELEVEN) and len(data) == 1650, "11 comparison methods"
    )
    check(
        set(data[data.cohort == "original"].dataset) == ORIGINAL
        and set(data[data.cohort == "additional"].dataset) == EXTRA,
        "cohort membership",
    )
    check((data.groupby(ids + ["fold"]).seed.nunique() == 3).all(), "three schedules")
    check((data.budget == 8 * data.n + 2).all(), "common budget")
    folds = data.drop(columns="seed").groupby(ids + ["fold"], as_index=False).mean()
    compare(folds, read("comparison/folds"), ids + ["fold"])
    task = folds.drop(columns="fold").groupby(ids, as_index=False).mean()
    compare(task, read("comparison/by_task"), ids)
    task["test_hv_fold_sd"] = folds.groupby(ids).test_hv.std().to_numpy()
    task["delta_after_initial"] = task.test_hv - task.initial_hv
    measures = [
        "budget",
        "initial",
        "initial_hv",
        "test_hv",
        "discovery_hv",
        "delta_after_initial",
    ]
    macro = task.groupby(["cohort", "method"], as_index=False)[measures].mean()
    compare(macro, read("comparison/macro"), ["cohort", "method"])
    # Carry the original paired orientation, anchor minus the comparator.
    x = folds.pivot(
        index=["cohort", "dataset", "fold"], columns="method", values="test_hv"
    )
    pairs = x.rsub(x.anchor, axis=0).stack().rename("diff").reset_index()
    pairs = pairs[pairs.method != "anchor"]
    paired = pairs.groupby(ids, as_index=False).agg(
        delta=("diff", "mean"),
        min_fold=("diff", "min"),
        max_fold=("diff", "max"),
        wins=("diff", lambda s: (s > 1e-12).sum()),
        ties=("diff", lambda s: (s.abs() <= 1e-12).sum()),
    )
    compare(
        paired, read("comparison/paired").rename(columns={"comparator": "method"}), ids
    )
    stats = []
    for (cohort, method), grp in paired.groupby(["cohort", "method"]):
        z = grp.delta
        loo = (z.sum() - z) / (len(z) - 1)
        stats.append(
            dict(
                cohort=cohort,
                method=method,
                paired_delta=z.mean(),
                median=z.median(),
                wins=(z > 1e-12).sum(),
                ties=(abs(z) <= 1e-12).sum(),
                losses=(z < -1e-12).sum(),
                loo_low=loo.min(),
                loo_high=loo.max(),
            )
        )
    stats = pd.DataFrame(stats)
    compare(
        stats,
        read("comparison/comparisons").rename(columns={"comparator": "method"}),
        ["cohort", "method"],
    )
    paired = paired.rename(
        columns=dict(delta="anchor_minus_method", wins="fold_wins", ties="fold_ties")
    )
    stats = stats.rename(
        columns=dict(
            paired_delta="anchor_minus_method",
            wins="task_wins",
            ties="task_ties",
            losses="task_losses",
        )
    )
    return merged(
        task.merge(paired, how="left", on=ids),
        macro.merge(stats, how="left", on=["cohort", "method"]),
    )


def search(extension):
    raw = read("searches")
    ids = ["dataset", "method"]
    check(
        len(raw) == 630
        and set(raw.method) == set(SEVEN)
        and (raw.queries == raw.budget).all(),
        "7 search methods",
    )
    folds = raw.groupby(ids + ["fold"], as_index=False)[
        [
            "n",
            "budget",
            "initial",
            "queries",
            "points",
            "discovery_hv",
            "test_hv",
            "vs_paths",
            "vs_plain",
            "vs_minpi",
        ]
    ].mean()
    task = folds.drop(columns="fold").groupby(ids, as_index=False).mean()
    spread = folds.groupby(ids, as_index=False).agg(
        sd=("test_hv", "std"), low=("vs_paths", "min"), high=("vs_paths", "max")
    )
    task = task.merge(spread, on=ids)
    compare(
        task.rename(columns={"test_hv": "hv", "vs_paths": "diff"}),
        read("hypervolume"),
        ids,
    )
    repeated = extension.query(
        "cohort=='original' and method in ['plain','minpi'] and dataset!='ALL'"
    )
    compare(
        task[task.method.isin(["plain", "minpi"])],
        repeated[ids + ["test_hv", "discovery_hv"]],
        ids,
    )
    macro = task.groupby("method", as_index=False)[
        [
            "queries",
            "initial",
            "points",
            "test_hv",
            "discovery_hv",
            "vs_paths",
            "vs_plain",
            "vs_minpi",
        ]
    ].mean()
    return merged(task, macro)


def deletion(raw, timing):
    check(
        len(raw) == 990 and not raw.duplicated(KEY + ["method"]).any(), "deletion keys"
    )
    values = raw.merge(
        timing[["dataset", "fold", "track", "full"]],
        on=["dataset", "fold", "track"],
        validate="many_to_one",
    )
    values["removed"] = values.n * values.compression
    values["retained_test"] = values.full + values.delta
    cols = [
        "n",
        "k",
        "removed",
        "active",
        "veto",
        "compression",
        "breach",
        "full",
        "retained_test",
        "delta",
        "gate_delta",
        "raw_loss",
        "loss",
        "lost",
    ]
    ids = ["track", "alpha", "dataset", "method"]
    folds = values.groupby(ids + ["fold"], as_index=False)[cols].mean()
    task = folds.groupby(ids, as_index=False)[cols].mean()
    task["delta_fold_sd"] = folds.groupby(ids).delta.std().to_numpy()
    compare(task[task.alpha == 0.95], read("policies"), ["track", "dataset", "method"])
    macro = task.groupby(["track", "alpha", "method"], as_index=False)[
        [
            "k",
            "removed",
            "active",
            "veto",
            "compression",
            "breach",
            "raw_loss",
            "loss",
            "lost",
        ]
    ].mean()
    return merged(task, macro)


def witnesses(raw):
    w = read("witnesses")
    den = raw[raw.method == "minpi"]
    count = (
        w.groupby(KEY).size().reindex(pd.MultiIndex.from_frame(den[KEY]), fill_value=0)
    )
    check(
        (count.to_numpy() == den.k.to_numpy()).all(), "witness counts vs proposed masks"
    )
    for law in ("permutation", "uniform"):
        prob = w[law + "_mass"]
        for draws in [1, 2, 4, 8, 16, 25, 32, 64]:
            np.testing.assert_allclose(
                w[f"{law}_{draws}"], 1 - (1 - prob) ** draws, atol=1e-12
            )
    w["drop"] = w.before - w.after
    w["gate_drop"] = w.gate_before - w.gate_after
    keys = ["track", "alpha", "dataset"]

    def roll(ids):
        base = den.groupby(ids).agg(
            games=("k", "size"),
            features_checked=("n", "sum"),
            flagged=("k", "sum"),
            games_with_flags=("k", lambda v: (v > 0).sum()),
        )
        flags = w.groupby(ids)
        counts = flags.repeats.agg(["count", "sum"]).rename(
            columns={"count": "checked", "sum": "repeated"}
        )
        result = base.join(counts).fillna(0).astype(int)
        result["repeat_rate"] = result.repeated / result.checked
        result["flag_rate"] = result.flagged / result.features_checked
        means = [c for c in w if c.startswith(("permutation_", "uniform_"))] + ["hits"]
        if "dataset" in ids:
            means += [
                "min_delta",
                "shapley",
                "banzhaf",
                "loo",
                "before",
                "after",
                "drop",
                "slack",
                "gate_before",
                "gate_after",
                "gate_drop",
            ]
        return result.join(flags[means].mean()).reset_index()

    return merged(roll(keys), roll(keys[:2]))


def protection():
    df = read("protection/folds")
    check(
        len(df) == 180
        and not df.duplicated(["track", "dataset", "fold", "method"]).any(),
        "front protection rows",
    )
    ref = json.loads((BASE / "protection/summary.json").read_bytes())
    counts = [
        "active",
        "breach",
        "lost",
        "veto",
        "proposed",
        "removed",
        "raw_changed",
        "kept_changed",
    ]

    def roll(ids):
        grouped = df.groupby(ids)
        means = ["compression", "raw_loss", "loss"]
        if "dataset" in ids:
            means += ["gate_delta", "delta", "utility_change_vs_minpi"]
        return pd.concat(
            [
                grouped.size().rename("rotations"),
                grouped[counts].sum(),
                grouped[means].mean(),
            ],
            axis=1,
        ).reset_index()

    ids = ["track", "method"]
    task = roll([*ids, "dataset"])
    total = roll(ids)
    for row in total.to_dict("records"):
        tr, m = row["track"], row["method"]
        r = ref[tr][m]
        for key in ["rotations", *counts, "compression", "loss"]:
            np.testing.assert_allclose(
                row[key], r["mean_loss" if key == "loss" else key], atol=1e-12
            )
        for _, v in task[(task.track == tr) & (task.method == m)].iterrows():
            np.testing.assert_allclose(
                v.delta, r["mean_test_change"][v.dataset], atol=1e-12
            )
    return merged(task, total)


def benchmark():
    data = json.loads((BASE / "speed.json").read_bytes())
    rows = []
    for sample in data["runs"]:
        methods = sample["methods"]
        for key in ("quota", "labels", "witnesses"):
            check(methods["lazy"][key] == methods["independent"][key], f"lazy {key}")
        for m, s in methods.items():
            rows.append(
                dict(
                    dataset=sample["dataset"],
                    method=m,
                    **{
                        k: s[k]
                        for k in (
                            "fits",
                            "wall_s",
                            "cpu_s",
                            "harmful",
                            "unique_masks",
                            "skipped",
                            "quota",
                        )
                    },
                )
            )
    groups = pd.DataFrame(rows).groupby(["dataset", "method"])
    check(len(groups) == 6 and groups.size().eq(3).all(), "speed seeds")
    summary = groups.median()
    summary["wall_min_s"] = groups.wall_s.min()
    summary["wall_max_s"] = groups.wall_s.max()
    for (name, m), v in summary.iterrows():
        for k, x in data["medians"][name][m].items():
            np.testing.assert_allclose(v[k], x, atol=1e-12)
        baseline = data["medians"][name]["independent"]
        summary.loc[(name, m), "wall_speedup"] = baseline["wall_s"] / v.wall_s
        summary.loc[(name, m), "fit_reduction"] = 1 - v.fits / baseline["fits"]
    return summary.reset_index()


def history(frames):
    x = frames["comparison"].query("dataset=='ALL'").set_index(["cohort", "method"])
    s = frames["search"].query("dataset=='ALL'").set_index("method")
    d = frames["deletion"].query("dataset=='ALL' and alpha==.95")
    w = frames["witnesses"].query("dataset=='ALL' and alpha==.95")
    p = frames["protection"].query("dataset=='ALL'")
    rows = []

    def table(title, header, entries):
        rows.extend(
            [
                "",
                f"## {title}",
                "",
                f"| {header} |",
                "|---|" + "---:|" * header.count("|"),
            ]
        )
        rows.extend(f"| {entry} |" for entry in entries)

    rows.extend(
        [
            "# 历史实验对比",
            "",
            "原六任务中，改进版 anchor 的测试超体积超过原 MinPI。新增四任务上仅两胜两负，ExtraTrees 排序后继续搜索的均值最高。去掉多阈值惩罚后，两组均值只降低了 0.000207 和 0.000040，难以将整体提升归因于惩罚。",
            "",
            "本页单列旧实验，未并入论文后续的固定大小子集研究。原六任务为 Spambase、Madelon、ISOLET、Gisette、Credit-Card-Fraud 和 Abalone。新增四任务为 Breast Cancer、Wine、Diabetes 和 Digits。各任务先在折内平均三个搜索种子，再平均五折，组内任务等权。折间训练数据重叠。表内 ALL 行按此规则计算，证据计数、保护计数和计时另见各节。空白表示不适用。",
            "",
            "两轮搜索均使用岭模型，发现集锁定解后再读取测试表现。HV 越高越好，目标为原分析维数 n 下的保留比例和 1 减去截断至 [0,1] 的效用，参考点为 (1.1,1.1)。每次计入起点、筛选路径和后续搜索的 8n+2 个发现集子集。排序模型、门控及测试另计。分类使用 AUC，ISOLET、Wine 和 Digits 使用多分类 AUC，回归使用 R²。表中原始效用和变化只按任务给出。",
        ]
    )
    table(
        "扩展比较 · 1,650 次搜索",
        "策略 | 原六任务初始 HV | 完整 HV | 新四任务初始 HV | 完整 HV",
        (
            m
            + " | "
            + " | ".join(
                f"{x.loc[(c, m), z]:.6f}"
                for c in ("original", "additional")
                for z in ("initial_hv", "test_hv")
            )
            for m in ELEVEN
        ),
    )
    rows.extend(
        [
            "",
            "初始阶段的查询数不等。四种排序法的初始 HV 来自 0 到 n 的完整前缀链。sfs 为逐步前向选择。anchor 先探测四个贪心邻域，再按末次增益减去下降阈值区间并集的长度排序。另三行分别去掉惩罚、只检查单一阈值、使用最大降幅。",
            "",
            "anchor 比原 MinPI 平均高 0.006549 和 0.001733。新增任务逐一剔除后差值范围为 −0.000629 到 +0.004013。原六任务中 max_drop 比 anchor 高 0.000124。",
            "",
            "[汇总与逐任务指标](history_comparison.csv) 中 anchor_minus_method 为 anchor 减对应策略，胜负按此方向，平局容差 10⁻¹²。test_u_10、25、50 和 size 为按 10%、25%、50% 特征上限选择的测试效用与实际特征数，向下取整且上限至少为一。[逐种子](../comparison/runs.csv) · [配对差异](../comparison/comparisons.csv) · [排序变化](../comparison/mechanism.csv) · [原方案](../comparison/PROTOCOL.md)",
        ]
    )
    table(
        "原六任务 · 630 次搜索",
        "策略 | 发现 HV | 测试 HV | 减 paths | 减 plain | 减 minpi",
        (
            m
            + " | "
            + " | ".join(
                f"{s.loc[m, z]:.6f}"
                for z in ("discovery_hv", "test_hv", "vs_paths", "vs_plain", "vs_minpi")
            )
            for m in SEVEN
        ),
    )
    rows.extend(
        [
            "",
            "plain 为直接搜索，paths 支付相同的路径查询后保留全部维度。原 MinPI 比 paths 高 0.000380，比直接搜索低 0.002299。两轮原六任务的 plain 和 minpi 重复使用相同轨迹，不能重复计作新证据。",
            "",
            "[逐任务汇总](history_search.csv) 中 sd 为五折测试 HV 的样本标准差，low 和 high 为相对 paths 的折内差值范围。[原表](../hypervolume.csv) · [逐种子搜索](../searches.csv)",
        ]
    )

    def number(value):
        return "—" if pd.isna(value) else f"{value:.6f}"

    table(
        "删除策略 · α = 0.95",
        "实验与方法 | 提议数 | 压缩率 | 实删率 | 否决率 | 测试越界率 | 发现 HV 损失",
        (
            f"{r.track} / {r.method} | {r.k:.2f} | {r.compression:.2%} | {r.active:.2%} | {r.veto:.2%} | {r.breach:.2%} | {number(r.loss)}"
            for r in d.itertuples()
        ),
    )
    rows.extend(
        [
            "",
            "exact 和 tree 各在八个特征组上穷举全部 256 个子集，分别用岭模型和决策树。search 对最多 100 组抽四条排列路径。各方法匹配门控前的 MinPI 提议数，loo_auto 单独用留一效用决定数量。random 在小面板上先平均所有同大小方案，在采样实验中每个种子抽一个方案。",
            "",
            "压缩率为实删特征比例，实删率为发生删除的试验比例。否决率和测试越界率以全部试验为分母。门控效用相对全模型下降超过 0.005（分类）或 0.01（回归）时取消整批删除。测试越界使用同一界值。loss 为门控后限制可用特征造成的穷举发现 HV 损失，raw_loss 为门控前的值。delta 为保留模型减全模型的测试效用，gate_delta 为提议模型减全模型的门控效用。",
            "",
            "[全部阈值、方法和任务](history_deletion.csv) · [原逐折记录](../deletion.csv) · [默认阈值原表](../policies.csv)",
        ]
    )
    table(
        "阈值跨越在独立门控集上的复现 · α = 0.95",
        "实验 | 有标记的试验 | 复现条数 / 标记条数 | 复现率",
        (
            f"{r.track} | {r.games_with_flags}/{r.games} | {r.repeated}/{r.checked} | {r.repeat_rate:.2%}"
            for r in w.itertuples()
        ),
    )
    rows.extend(
        [
            "",
            "按每个试验中每个被标记的特征计一次，同一特征可跨折、跨种子重复出现。复现要求同一对子集在门控集按门控全模型重算的阈值两侧发生同向跨越。此处按证据条数合并。穷举面板另给每个被标记特征按排列或均匀子集抽样的理论命中概率均值，K 次独立抽样按 1−(1−p)ᴷ 计算。",
            "",
            "[各阈值与抽样预算](history_witnesses.csv) · [原始跨越记录](../witnesses.csv)",
        ]
    )
    table(
        "保护发现集前沿 · 每行 30 个任务与折组合",
        "实验与策略 | 提议总数 | 实删总数 | 压缩率 | 损失 HV 的折数 | 测试越界折数",
        (
            f"{r.track} / {r.method} | {r.proposed} | {r.removed} | {r.compression:.2%} | {r.lost} | {r.breach}"
            for r in p.itertuples()
        ),
    )
    rows.extend(
        [
            "",
            "protect 在 MinPI 删除前保护每个非支配点的一个代表解涉及的全部特征。union_only 直接保留这些特征的并集，再走同样门控。两者按构造都保住了完整发现前沿，仍有测试越界。表中 active、veto、breach、lost、raw_changed、kept_changed 均为折数，后两项相对原 MinPI。",
            "",
            "[逐任务汇总](history_protection.csv) · [原逐折表](../protection/folds.csv) · [原汇总](../protection/summary.json)",
        ]
    )
    table(
        "XGBoost 微基准 · 三个种子的中位数",
        "任务与采样法 | 拟合次数 | 墙钟秒 | CPU 秒 | 相对加速 | 标记数",
        (
            f"{r.dataset} / {r.method} | {r.fits:.0f} | {r.wall_s:.2f} | {r.cpu_s:.2f} | {r.wall_speedup:.2f}× | {r.harmful:.0f}"
            for r in frames["speed"].itertuples()
        ),
    )
    rows.extend(
        [
            "",
            "只测第 0 折、四次抽样、100 轮 CPU XGBoost。六个单线程工作进程并行，预热后计时，不含加载和预处理。加速比为 independent 墙钟中位数除以本行中位数。lazy 与 independent 各种子的标签和首个证据相同。paths 改变了抽样路径，Madelon 标记数也变了。",
            "",
            "[微基准中位数与范围](history_speed.csv) · [原记录](../speed.json) · [原六任务每折平均开销](history_timing.csv) · [90 个运行的计时](../timings.csv)。后两表按整个实验共享缓存计数，不能归给单个方法。",
            "",
            "在 Icomp 目录运行 `..\\venv\\Scripts\\python.exe -B code\\collect_tracks.py` 可重新生成本页和 CSV。[历史会议版原始结果](../../results/icomp2026_formal/icomp2026-formal-v1/tables/publication/raw_metrics.csv) 另存。",
        ]
    )
    return "\n".join(rows) + "\n"


def main():
    timing = read("timings")
    raw = read("deletion")
    extension = comparison()
    frames = dict(
        comparison=extension,
        search=search(extension),
        deletion=deletion(raw, timing),
        witnesses=witnesses(raw),
        protection=protection(),
        speed=benchmark(),
        timing=timing.drop(columns=["fold"])
        .groupby(["track", "dataset"], as_index=False)
        .mean(),
    )
    doc = history(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    for label, frame in frames.items():
        frame.to_csv(OUT / f"history_{label}.csv", index=False)
    (OUT / "history.md").write_text(doc, encoding="utf-8")
    print({key: len(frame) for key, frame in frames.items()})


if __name__ == "__main__":
    main()
