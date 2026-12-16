"""Change only the selector seed, keeping data, model and metric paired."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.fused_peer.selector import select_v4
from research.peer_validation.report import EPS
from research.residual_peer.benchmark import panels, registry
from research.residual_peer.report import load_arms, table
from research.residual_peer.selector import select_unadjusted, select_v6


SEEDS = range(863001, 863009)
METHODS = {"v4": select_v4, "v6": select_v6, "unadjusted": select_unadjusted}
LABELS = {"v4": "V4", "v6": "V6", "unadjusted": "V6 未校正"}
PAIRS = [("v6", "v4"), ("unadjusted", "v4"), ("v6", "unadjusted")]


def trials(ref):
    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired data at {i}")
        x = case.selection_X()
        cache = {}
        for seed in SEEDS:
            out = dict(case_id=i, panel=panel, cohort=row.cohort, dataset=row.dataset,
                       p=row.p, metric=row.metric, task=row.task, seed=seed)
            picks = {}
            for name, select in METHODS.items():
                cols, counts = select(x, case.y, task=case.task, seed=seed)
                picks[name] = cols
                if name != "v4":
                    diff = int(np.setdiff1d(cols, picks["v4"], assume_unique=True).size)
                    if diff != counts["exchanged"] or len(cols) != len(picks["v4"]):
                        raise ValueError(f"Unexpected support change at {i}, {seed}")
                    out[f"exchanged_{name}"] = diff
                    out[f"activated_{name}"] = counts["activated"]
            out["k"] = len(picks["v4"])
            hashes = {name: panels.bench.digest(cols) for name, cols in picks.items()}
            different = len(set(hashes.values())) > 1
            # For identical selections the paired difference is exactly zero.
            # Only fit a new model if it contributes to a nontrivial comparison.
            for name, key in hashes.items():
                if different and key not in cache:
                    cache[key] = float(case.score(*case.predict(picks[name])))
                    if not np.isfinite(cache[key]):
                        raise ValueError(f"Invalid prediction score at {i}, {seed}")
                out[f"cols_{name}"] = key
                out[f"score_{name}"] = cache[key] if different else np.nan
            for a, b in PAIRS:
                out[f"{a}_vs_{b}"] = cache[hashes[a]] - cache[hashes[b]] if different else 0.
            yield out
        if ix % 50 == 0:
            print(f"{ix}/{len(ref)} distinct inputs", flush=True)


def wtl(d):
    up, down = int((d > EPS).sum()), int((d < -EPS).sum())
    return f"{up} / {len(d)-up-down} / {down}"


def describe(frame, ref):
    lines = ["# 选列种子的敏感性", "",
             f"以训练特征、训练目标、测试特征和测试目标四项哈希去重，同一输入取编号最小的配置，共 {len(ref)} 份。"
             f"各换用 {len(SEEDS)} 个选列种子（{SEEDS.start} 至 {SEEDS.stop-1}）。保持划分、预测模型、训练模型使用的种子及指标不变。"
             "各方法重新确定列数，逐个种子核对同宽。没有变化的列集得分差记零。若三者相同，跳过拟合，明细的绝对得分留空。"
             "不同种子共用同一测试集。这里只检验选列稳定性，不计入正式耗时或新数据集数量。", "",
             "第一组胜平负按逐次得分差统计，第二组先对同一份输入的八次差值取均值，再按正负统计。"
             "绝对差不超过 10⁻¹² 计平。至少 6 胜或 6 负按同一输入的八次结果计数。", ""]
    rows = []
    for label, g in [("全部", frame), ("主实验", frame[frame.panel.eq("main")]),
                     ("补充实验", frame[frame.panel.ne("main")]), ("光谱", frame[frame.cohort.eq("spectra")]),
                     ("超过 2,048 列", frame[frame.p.gt(2048)])]:
        for a, b in PAIRS:
            d = g[f"{a}_vs_{b}"]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            changed = g[f"cols_{a}"].ne(g[f"cols_{b}"])
            rows.append([label, f"{LABELS[a]} 对 {LABELS[b]}", len(means), len(d), int(changed.sum()),
                         wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}", wtl(means),
                         f"{(wins >= 6).sum()} / {(losses >= 6).sum()}"])
    table(lines, ["范围", "比较", "输入", "次数", "换列", "逐次胜 / 平 / 负", "增 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 至少一轮换列的数据集", "",
                  "按数据集、指标统计所有输入与种子。平均变化均相对 V4，包含未换列的零差值。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "V6 胜 / 平 / 负", "V6 平均变化",
                  "未校正胜 / 平 / 负", "未校正平均变化"], (
        [name, metric, g.case_id.nunique(), len(g), wtl(g.v6_vs_v4), f"{g.v6_vs_v4.mean():+.6f}",
         wtl(g.unadjusted_vs_v4), f"{g.unadjusted_vs_v4.mean():+.6f}"]
        for (name, metric), g in frame.groupby(["dataset", "metric"])
        if g.exchanged_unadjusted.any() or g.exchanged_v6.any()))
    lines.extend(["[逐输入、逐种子列集哈希和得分差](stability.csv)", ""])
    return "\n".join(lines)


def run(folder):
    ref = load_arms(folder / "paired.csv")["v4"].drop_duplicates(list(panels.HASHES))
    with threadpool_limits(1):
        df = pd.DataFrame(trials(ref)).sort_values(["case_id", "seed"])
    expected = pd.MultiIndex.from_product([ref.index, SEEDS])
    if not df.set_index(["case_id", "seed"]).index.equals(expected):
        raise ValueError("Missing or repeated trials")
    df.to_csv(folder / "stability.csv", index=False)
    (folder / "stability.md").write_text(describe(df, ref), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
