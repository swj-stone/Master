"""Separate synthetic test of a known complementary pair. No tuning or timing."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.fused_peer.selector import select_contrast, select_v4
from research.selective_peer.selector import select_marginal
from research.selective_peer.report import table


N_TRAIN, N_TEST, SEEDS = 384, 768, 128
SIZES, LEVELS = (32, 128, 512), (0, 2, 4)


def score(data, target, cols, classification):
    """Standardize on training rows and fit ridge with an unpenalized intercept."""
    a = data[:, cols]
    tr = a[:N_TRAIN]
    z = (a - tr.mean(axis=0)) / tr.std(axis=0)
    x, y = z[:N_TRAIN], target[:N_TRAIN]
    gram = x.T @ x + np.sqrt(N_TRAIN) * np.eye(len(cols))
    beta = np.linalg.solve(gram, x.T @ (y-y.mean()))
    pred, truth = z[N_TRAIN:] @ beta + y.mean(), target[N_TRAIN:]
    if classification:
        return .5 * ((pred[truth > 0] > 0).mean() + (pred[truth < 0] <= 0).mean())
    return 1 - ((truth-pred)**2).sum() / ((truth-truth.mean())**2).sum()


def cases():
    for seed in range(74001, 74001+SEEDS):
        rng = np.random.default_rng(seed)
        data = rng.normal(size=(N_TRAIN+N_TEST, max(SIZES)))
        # Randomize locations so the two signals never get a tie-breaking advantage.
        common, noise = rng.normal(size=(2, len(data)))
        pair = data[:, :2].copy()
        signal = (pair[:, 0]-pair[:, 1]) / np.sqrt(2.)
        data[:, 2:8] += .4*signal[:, None]  # six competing, noisy proxies
        response = signal + noise
        for p in SIZES:
            order = rng.permutation(p)
            ids = np.flatnonzero(order < 2)
            panel = (np.arange(p) if p <= 32 else
                     np.random.default_rng([seed, 963221]).choice(p, 8, replace=False))
            visible = int(np.isin(ids, panel).sum())
            for level in LEVELS:
                data[:, :2] = pair + level*common[:, None]
                features = data[:, order]
                for task in ("regression", "classification"):
                    binary = task == "classification"
                    y = np.where(response > 0., 1., -1.) if binary else response
                    args = features[:N_TRAIN], y[:N_TRAIN]
                    kw = dict(task=task, seed=seed)
                    base, _ = select_v4(*args, **kw)
                    rerank, _ = select_contrast(*args, **kw)
                    marginal, _ = select_marginal(*args, width=len(base), **kw)
                    assert len(base) == len(rerank) == len(marginal)
                    row = dict(seed=seed, p=p, task=task, noise_scale=level,
                               in_panel=visible, k=len(base), changed=int(not np.array_equal(base, rerank)))
                    for name, cols in (("v4", base), ("contrast", rerank), ("marginal", marginal)):
                        row["pair_"+name] = int(np.isin(ids, cols).all())
                        row["score_"+name] = score(features, y, cols, binary)
                    yield row


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        data = pd.DataFrame(cases())
    data.to_csv(folder / "mechanism.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    lines = ["# 共享噪声与同伴抽样", "",
             "每组 128 个种子。前两列各含独立标准正态信号，再加同一个强度为 a 的高斯噪声，随后打乱列序。两列相减可以消除共享噪声。另有六列为带噪代理。回归标签为标准化信号差加单位高斯噪声，分类按标签正负分组。训练 384 行，测试 768 行。三种方法使用相同列数，预测器为标准化后拟合的岭模型，分类使用零阈值。该检验独立于原 426 组。", "",
             "成对选中表示两列都进入模型，列出每组的成功次数。得分按种子取均值，回归用 R²，分类用平衡准确率。两列的总体相关系数为 a²/(1+a²)。", ""]
    rows = []
    for (task, p, level), g in data.groupby(["task", "p", "noise_scale"]):
        rows.append([task, p, level, f"{g.k.median():g}", int(g.changed.sum()),
                     *(int(g['pair_'+a].sum()) for a in ('v4', 'contrast', 'marginal')),
                     *(f"{g['score_'+a].mean():.5f}" for a in ('v4', 'contrast', 'marginal'))])
    table(lines, ["任务", "列数", "a", "K 中位数", "换列", "成对 V4", "成对重排", "成对边际",
                  "V4 得分", "重排得分", "边际得分"], rows)
    lines.extend(["## 同伴中能否抽到目标列", "",
                  "仅看有共享噪声的宽表，按同伴集合是否包含至少一列目标特征分组。相同种子在不同噪声水平重复使用，组数包含重复。分组只用于观察，未用于选列。", ""])
    data = data.loc[data.p.gt(32) & data.noise_scale.gt(0)].copy()
    data["visible"] = data.in_panel.gt(0)
    table(lines, ["任务", "列数", "命中", "组数", "成对 V4", "成对重排", "重排减 V4 均值"], (
        [task, p, "是" if visible else "否", len(g), int(g.pair_v4.sum()), int(g.pair_contrast.sum()),
         f"{(g.score_contrast-g.score_v4).mean():+.5f}"]
        for (task, p, visible), g in data.groupby(["task", "p", "visible"])))
    (folder / "mechanism.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
