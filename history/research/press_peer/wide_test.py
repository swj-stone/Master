"""Unseen synthetic tasks without a majority group among the vote leaders."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.crossfit_peer import wide
from research.crossfit_peer.mechanism import N_TRAIN, N_TEST
from research.crossfit_peer.selector import select_v8
from research.fused_peer.selector import select_v4
from research.press_peer.report import table, wtl
from research.press_peer.selector import select_v13
from research.selective_peer.selector import select_marginal
from research.vote_peer.selector import select_v12


SEEDS = range(886001,886017)
P = 4096


def cases():
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 57601])
        n = N_TRAIN+N_TEST
        a, c, d, noise = rng.normal(size=(4, n))
        x = rng.normal(size=(n, P))
        x[:, 0] = a
        x[:, 1:8] += a[:, None]
        order = rng.permutation(P)
        for background in ("dense","sparse"):
            if background=="sparse":
                x[:, 10:] *= rng.random(size=(n,P-10)) < .03
            for effect in (0.,.4):
                x[:, 8] = c-effect*a
                x[:, 9] = d-effect*a
                y = a+effect*(c+d)+noise
                z = x[:, order]
                train = z[:N_TRAIN]
                if np.any(train.std(axis=0)==0):
                    raise ValueError("Constant training feature")
                if background=="sparse":
                    train = sparse.csr_matrix(train)
                for task in ("regression","classification"):
                    target = y if task=="regression" else np.where(y>0, 1., -1.)
                    yield seed, background, effect, z, train, target, task, order


def evaluate():
    for seed, background, effect, x, train, target, task, order in cases():
        args, kw = (train,target[:N_TRAIN]), dict(task=task, seed=seed)
        arms = {name:f(*args, **kw)[0] for name, f in
                (("v4",select_v4), ("v8",select_v8), ("v12",select_v12))}
        trace = {}
        arms["v13"], info = select_v13(*args, trace=trace, **kw)
        arms["no_wide"] = select_v13(*args, wide=0, **kw)[0]
        arms["reuse"] = select_v13(*args, reuse=True, **kw)[0]
        arms["all_pairs"] = (np.union1d(np.setdiff1d(trace["base"], trace["removed"]), trace["incoming"])
                             if trace else arms["v4"])
        k = len(arms["v4"])
        arms["marginal"] = select_marginal(*args, width=k, **kw)[0]
        arms["random"] = np.sort(np.random.default_rng(seed).permutation(P)[:k])
        arms["full"] = np.arange(P)
        row = dict(seed=seed, background=background, effect=effect, task=task, k=k, wide=info["wide"],
                   generated=info["generated"], proposed=info["proposed"], accepted=info["accepted"])
        for name, cols in arms.items():
            if not np.array_equal(cols, np.unique(cols)) or len(cols)!=(P if name=="full" else k):
                raise ValueError(f"Different width in {name}")
            new = np.setdiff1d(cols, arms["v4"])
            row["signal_"+name] = int(effect>0)*int(np.isin(order[cols], [8,9]).sum())
            row["noise_"+name] = int((order[new] >= (10 if effect else 8)).sum())
        yield {**row, **wide.scores(x, target, arms, task)}


def describe(data):
    lines = ["# 分散主信号的 4,096 列测试", "",
             "独立生成 16 个种子，每个种子生成密集与稀疏背景、有无隐藏信号、二分类与回归共 8 个配置。"
             "每个配置 768 行训练，768 行测试，列号随机打乱。前八个信号观测为 A 与七个 A 加单位噪声。"
             "第九和第十列为 C − bA 和 D − bA，目标为 A + b(C + D) 加单位噪声，分类任务取目标符号。"
             "A、C、D 与各噪声相互独立且服从标准正态。b 为 0 或 0.4。"
             "其余列是独立标准正态噪声，稀疏背景中各元素另以 0.97 的概率置零，选列使用 CSR。"
             "b 非零时两列各自与连续目标的总体协方差为零，但与 A 一起能恢复 C 和 D。"
             "每个配置各个方法使用相同列数，只有全特征例外。试验不计时。", "",
             "按训练子集的均值和标准差缩放，在训练集上拟合与原合成面板相同的岭模型。"
             "同时比较只关闭高维扩展、只关闭留一复核、复用搜索行三项消融。"
             "隐藏列数统计每种方法保留下来的两列总数，最多 32。新增噪声按相对 V4 新加入的无关列计。"
             "配置共用底层样本，不能视为 128 个独立数据集。", ""]
    table(lines, ["背景", "b", "任务", "配置", "扩展提案", "V13 对 V8 胜 / 平 / 负",
                  "V13 对 V12 胜 / 平 / 负", "隐藏列 V13 / V8 / V12", "新增噪声 V13 / 全收",
                  "V13", "V8", "V12", "关闭扩展", "全收", "复用搜索行", "同宽边际", "同宽随机", "全特征"], (
        [bg, b, task, len(g), g.generated.sum(), wtl(g.score_v13-g.score_v8), wtl(g.score_v13-g.score_v12),
         f"{g.signal_v13.sum()} / {g.signal_v8.sum()} / {g.signal_v12.sum()}",
         f"{g.noise_v13.sum()} / {g.noise_all_pairs.sum()}",
         *(f"{g['score_'+a].mean():.5f}" for a in ("v13","v8","v12","no_wide","all_pairs","reuse",
                                                  "marginal","random","full"))]
        for (bg, b, task), g in data.groupby(["background", "effect", "task"])))
    lines.extend(["[逐组记录](wide_test.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    if len(data)!=len(SEEDS)*8 or data.duplicated(["seed","task","effect","background"]).any():
        raise ValueError("Incomplete new test")
    data.to_csv(folder/"wide_test.csv", index=False)
    (folder/"wide_test.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} additional high-dimensional tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
