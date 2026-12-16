"""Check proposal coverage and filtering on fresh, wide synthetic designs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from research.crossfit_peer.mechanism import METHODS, N_TEST, N_TRAIN, TASKS, select
from research.fast_single.selector import PEERS
from research.peer_validation.report import EPS
from research.selective_peer.report import table


P = 4096
COPIES = (P // 4, 16)
SEEDS = range(866001, 866033)


def designs(seed):
    """Pair the two copy counts by latent draws, measurement noise and column order."""
    rng = np.random.default_rng([seed, P, 81529])
    z = rng.normal(size=(N_TRAIN + N_TEST, 7))
    response = z[:, 0] + rng.normal(size=len(z)) + .35 * z[:, 1:].sum(axis=1)
    features = rng.normal(size=(len(z), P))
    features[:, :6] = z[:, 1:]
    order = rng.permutation(P)
    for copies in COPIES:
        x = features[:, order]
        proxy = (order >= 6) & (order < 6 + copies)
        x[:, proxy] = z[:, :1] + .1 * x[:, proxy]
        # 0 irrelevant, 1 noisy strong-source proxy, 2 independent weak source.
        kind = np.zeros(P, dtype=np.int8)
        kind[order < 6] = 2
        kind[proxy] = 1
        for task in TASKS:
            target = np.where(response > 0., 1., -1.) if task == "classification" else response
            yield copies, task, x, target, kind


def scores(x, y, arms, task):
    """Use the n by n dual system for each distinct support, including all columns."""
    train, target = x[:N_TRAIN], y[:N_TRAIN]
    z = (x - train.mean(axis=0)) / train.std(axis=0)
    mean = target.mean()
    truth = y[N_TRAIN:]
    cache, result = {}, {}
    for name, cols in arms.items():
        key = cols.astype(np.int64, copy=False).tobytes()
        if key not in cache:
            design = z[:N_TRAIN, cols]
            kernel = design @ design.T
            kernel.flat[::N_TRAIN+1] += np.sqrt(N_TRAIN)
            dual = solve(kernel, target - mean, assume_a="pos")
            pred = z[N_TRAIN:, cols] @ (design.T @ dual) + mean
            if task == "classification":
                score = .5 * ((pred[truth > 0] > 0).mean() + (pred[truth < 0] <= 0).mean())
            else:
                score = 1 - ((truth-pred)**2).sum() / ((truth-truth.mean())**2).sum()
            if not np.isfinite(score):
                raise ValueError(f"Invalid wide score for {name}")
            cache[key] = score
        result["score_"+name] = cache[key]
    return result


def cases():
    for seed in SEEDS:
        # Reconstruct the common V4/V6/V8 panel for diagnostics only.
        peers = np.random.default_rng([seed, 963221]).choice(P, PEERS, replace=False)
        for copies, task, x, y, kind in designs(seed):
            arms, counts, proposed, accepted = select(x[:N_TRAIN], y[:N_TRAIN], task, seed)
            row = dict(seed=seed, p=P, task=task, copies=copies, k=len(arms["v4"]),
                       proxy_peers=int((kind[peers] == 1).sum()), **counts)
            for name, cols in (("proposed", proposed), ("accepted", accepted)):
                row["weak_"+name] = int((kind[cols] == 2).sum())
                row["noise_"+name] = int((kind[cols] == 0).sum())
            for name, cols in arms.items():
                row["weak_"+name] = int((kind[cols] == 2).sum())
            yield {**row, **scores(x, y, arms, task)}


def describe(data):
    lines = ["# 4,096 列上的换列复核覆盖范围", "",
             f"共 {len(data)} 组，使用种子 {SEEDS.start} 至 {SEEDS.stop-1}。每组 768 行训练、768 行独立测试。"
             "按种子共享七个独立标准正态源、噪声及随机列序。强源有 1,024 或 16 列带独立噪声的观测，"
             "噪声标准差为 0.1。其余六个弱源各观测一列，剩余列均为无关标准正态噪声。"
             "响应为强源加弱源总和的 0.35 倍，再加独立单位正态噪声。分类按响应正负分组。", "",
             "选择器只接触训练行。V6 指未校正版。各选择器与 V4 同宽，同宽边际和随机使用给定的 K。"
             "每个任务和代理数有 32 组。此处只检验在特定生成条件下的覆盖与测试表现，独立于 426 组计时。", "",
             "## 复核覆盖", "",
             "抽中代理表示八个初始同伴里至少有一个强源代理。建议、复核和接受的组数均要求相应列数大于零。"
             "后三列为各步骤的列数合计。没有提议的配置未检验复核规则。", ""]
    head = ["任务", "强源代理数"]
    coverage, sources, performance = [], [], []
    for (task, copies), g in data.groupby(["task", "copies"], sort=False):
        key = [TASKS[task], copies]
        counts = g[["proposed", "checked", "accepted"]]
        coverage.append([*key, len(g), f"{g.k.median():g}", g.proxy_peers.gt(0).sum(),
                         *counts.gt(0).sum(), *counts.sum()])
        sources.append([*key, g.weak_proposed.sum(), g.weak_accepted.sum(), g.noise_proposed.sum(),
                        g.noise_accepted.sum(), *(f"{g['weak_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v8"))])
        diff = g.score_v8 - g.score_unadjusted
        up, down = (diff > EPS).sum(), (diff < -EPS).sum()
        performance.append([*key, *(f"{g['score_'+m].mean():.5f}" for m in METHODS),
                            f"{diff.mean():+.5f}", f"{up} / {len(g)-up-down} / {down}"])
    table(lines, [*head, "组数", "K 中位数", "抽中代理组", "建议组", "复核组", "接受组",
                  "建议列", "复核列", "接受列"], coverage)
    lines.extend(["## 候选列来源", "",
                  "生成时标记换入列是否对应弱源或无关噪声，其他候选为强源代理。"
                  "前四列为建议和接受的列数合计，末三列为最终选中的六个弱源列数均值。", ""])
    table(lines, [*head, "弱源建议", "弱源接受", "无关建议", "无关接受", "弱源 V4", "弱源 V6", "弱源 V8"], sources)
    lines.extend(["## 测试得分", "",
                  "按训练均值和标准差缩放特征，在所有训练行上通过对偶方程拟合岭模型，"
                  "截距不惩罚，惩罚系数为 √768。回归报告平均 R²，分类报告零阈值下的平均平衡准确率。"
                  "差值和胜平负均以 V8 减 V6 计算，绝对差不超过 10⁻¹² 计平，包含未复核的配置。", ""])
    table(lines, [*head, *METHODS.values(), "Δ 对 V6", "胜 / 平 / 负"], performance)
    lines.extend(["[高维合成实验明细](wide.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(cases())
    expected = set(product(SEEDS, COPIES, TASKS))
    observed = set(data[["seed", "copies", "task"]].itertuples(index=False, name=None))
    if observed != expected or len(data) != len(expected) or not data.weak_full.eq(6).all():
        raise ValueError("Missing or invalid wide configurations")
    report = describe(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "wide.csv", index=False)
    (folder / "wide.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
