"""Fresh, paired 4096-column tasks with hidden or redundant complementary sources."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.conditional_dense.original_tasks.paper_splits import f_support
from research.consensus_peer.report import table, wtl
from research.consensus_peer.selector import select_v9
from research.crossfit_peer import mechanism as small, wide


SEEDS = range(868001, 868025)
DESIGNS = {"none": "仅强源", "plain": "普通弱源", "masked": "零边际弱源", "copies": "零边际且重复"}
METHODS = {"v9": "V9", **small.METHODS, "F": "同宽 F"}


def designs(seed):
    rng = np.random.default_rng([seed, 3049])
    n, p = small.N_TRAIN + small.N_TEST, wide.P
    strong, latent, eps = rng.normal(size=(n, 1)), rng.normal(size=(n, 4)), rng.normal(size=n)
    noise, order = rng.normal(size=(n, p)), rng.permutation(p)
    for design in DESIGNS:
        x = noise.copy()
        x[:, :16] = strong + .1*noise[:, :16]
        x[:, 16:20] = latent
        kind = np.zeros(p, dtype=np.int64)
        kind[:16] = -1
        y = strong[:, 0] + eps
        if design != "none":
            kind[16:20] = np.arange(1, 5)
            y += .35*latent.sum(axis=1)
        if design in ("masked", "copies"):
            x[:, 16:20] -= .35*strong
        if design == "copies":
            x[:, 20:35] = x[:, 16:17] + .05*noise[:, 20:35]
            kind[20:35] = 1
        x = x[:, order]
        for task in small.TASKS:
            target = np.where(y > 0., 1., -1.) if task == "classification" else y
            yield design, task, x, target, kind[order]


def evaluate():
    n = small.N_TRAIN
    for seed in SEEDS:
        for design, task, x, y, kind in designs(seed):
            arms = small.select(x[:n], y[:n], task, seed)[0]
            k = len(arms["v4"])
            arms["F"] = f_support(x[:n], y[:n], task, k)
            arms["v9"], info = select_v9(x[:n], y[:n], task=task, seed=seed)
            row = dict(seed=seed, task=task, design=design, k=k, adaptive=info["adaptive"],
                       exchanged=info["exchanged"])
            for name, cols in arms.items():
                if (len(cols) != (wide.P if name == "full" else k) or cols.min() < 0
                        or cols.max() >= wide.P or len(np.unique(cols)) != len(cols)):
                    raise ValueError(f"Invalid support at {seed} for {name}")
                kinds = kind[cols]
                row["distinct_"+name] = np.unique(kinds[kinds > 0]).size
                row["weak_"+name] = (kinds > 0).sum()
                row["null_"+name] = (kinds == 0).sum()
            yield {**row, **wide.scores(x, y, arms, task)}
        if (seed-SEEDS.start+1) % 6 == 0:
            print(f"Challenge seed {seed}", flush=True)


def describe(data):
    lines = ["# 新种子下的互补信号与重复观测", "",
             "第一轮正式计时后新增的诊断，固定已锁定的 V9 参数。每组 4,096 列、768 行训练、768 行测试。"
             "24 个种子分别生成四个相关条件，每个条件同时考察回归和二分类。"
             "这些合成数据用于检验机制，未计入 426 组或运行时间。", "",
             "设 A、四个 B 和噪声均为独立标准正态变量。每组都有 16 列 A 的带噪测量，噪声标准差为 0.1。"
             "仅强源组的目标为 A 加标准正态噪声，其他组再加上四个 B 之和的 0.35 倍。"
             "普通弱源组直接观测 B。零边际组观测 B − 0.35 A，因而每一列与连续响应的总体协方差为零。"
             "最后一组再把第一个弱源的观测复制 15 次，各加标准差为 0.05 的独立噪声。"
             "相同种子共用潜变量、噪声和列置换，初选 K 仍由每个任务自行确定。", "",
             "预测器沿用 V8 的岭回归和训练集标准化，惩罚系数为 √768。"
             "测试得分为回归 R² 或按零阈值二分后的平衡准确率。所有选列方法逐组同宽。"
             "F、随机和边际对照直接获得 K，随机每组抽一次。下表按种子平均得分。", ""]
    groups = [(DESIGNS[d], small.TASKS[t], data[data.design.eq(d) & data.task.eq(t)])
              for d in DESIGNS for t in small.TASKS]
    table(lines, ["条件", "任务", "K 中位数", *METHODS.values(), "V9 对 V6 胜 / 平 / 负"], (
        [d, t, f"{g.k.median():g}", *(f"{g['score_'+a].mean():.5f}" for a in METHODS),
         wtl(g.score_v9 - g.score_unadjusted)] for d, t, g in groups))
    lines.extend(["## 选中的弱源", "",
                  "合成同伴和实际换列按配置计。换列相对 V4 统计，包含回退到 V6 后的换列。其余各项按种子取平均。"
                  "同一潜在弱源 B 有多列时，只计一个来源，弱源列数计入所有副本。噪声列不包含主信号的代理列。", ""])
    table(lines, ["条件", "任务", "合成同伴", "换列", "V4 不同弱源数", "V6 不同弱源数", "V9 不同弱源数",
                  "V9 弱源列", "V9 噪声列"], (
        [d, t, g.adaptive.sum(), g.exchanged.gt(0).sum(),
         *(f"{g[key].mean():.2f}" for key in ("distinct_v4", "distinct_unadjusted", "distinct_v9",
                                              "weak_v9", "null_v9"))] for d, t, g in groups))
    lines.extend(["[明细](challenge.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    keys = data.set_index(["seed", "design", "task"]).index
    expected = pd.MultiIndex.from_product([SEEDS, list(DESIGNS), list(small.TASKS)])
    if not keys.is_unique or len(keys) != len(expected) or len(expected.difference(keys)):
        raise ValueError("Missing fresh synthetic evaluations")
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "challenge.csv", index=False)
    (folder / "challenge.md").write_text(describe(data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
