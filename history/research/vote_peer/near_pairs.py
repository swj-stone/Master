"""Separate paired controls: do two almost identical measurements need two slots?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer import mechanism as small, wide
from research.vote_peer.replay import reference
from research.vote_peer.report import table, wtl
from research.vote_peer.stress import METHODS, select


SEEDS = range(884001, 884017)
WIDTHS = (128, 4096)
DESIGNS = {"identical": "完全相同", "noise": "只差噪声", "signal": "差值含有效信号"}


def tasks():
    n = small.N_TRAIN + small.N_TEST
    for seed, p in product(SEEDS, WIDTHS):
        rng = np.random.default_rng([seed, p, 123553])
        a, c, d, e, u, noise = rng.normal(size=(6, n))
        y = a + .45*c + .65*d + .35*e + noise
        features = rng.normal(size=(n, p))
        features[:, :16] = a[:, None] + .08*features[:, :16]
        features[:, 16] = c-.45*a
        features[:, 18] = e-.35*a
        order = rng.permutation(p)
        pair = np.flatnonzero(np.isin(order, [16, 17]))
        for name, diff in (("identical", 0.), ("noise", u), ("signal", d-.65*a)):
            features[:, 17] = features[:, 16] + .24*diff
            x = features[:, order]
            for task in small.TASKS:
                target = y if task == "regression" else np.where(y > 0., 1., -1.)
                yield seed, p, name, task, x, target, pair


def evaluate():
    n = small.N_TRAIN
    for seed, p, name, task, x, y, pair in tasks():
        train = x[:n], y[:n]
        arms, _, info = select(train, seed, task, p)
        trace = {}
        selected, _ = reference(*train, task, seed, trace=trace)
        if not np.array_equal(selected, arms["v12"]):
            raise ValueError(f"Independent replay differs at {seed}, {p}, {name}, {task}")
        for key in ("strict", "unchecked", "partial"):
            diverges = ((key != "strict" and info["blocked"]) or
                        (key != "unchecked" and any(t["near"] for t in trace["log"])))
            arms[key] = (reference(*train, task, seed, check_peers=key!="unchecked", strict=key=="strict",
                                   partial=key=="partial")[0]
                         if diverges else selected)
            if len(arms[key]) != len(selected):
                raise ValueError("Different widths in ablation")
        scorer = small.scores if p == WIDTHS[0] else wide.scores
        yield dict(seed=seed, p=p, design=name, task=task, k=len(selected),
                   rho=np.corrcoef(x[:n, pair].T)[0, 1], checked=info["checked"], blocked=info["blocked"],
                   **{"both_"+a: int(np.isin(pair, cols).all()) for a, cols in arms.items()},
                   **scorer(x, y, arms, task))


def describe(data):
    lines = ["# 高相关测量的差值有没有用", "",
             "每个宽度使用 16 个新种子，每组 768 行训练、768 行测试。"
             "A、C、D、E、U 和噪声独立服从标准正态分布。回归目标为 A + 0.45C + 0.65D + 0.35E 加单位噪声，"
             "二分类取回归目标符号。16 列为带标准差 0.08 独立噪声的 A，另有 E − 0.35A。"
             "第一列待检验测量是 C − 0.45A，第二列等于第一列再加上 0、0.24U 或 0.24(D − 0.65A)。"
             "其他列为独立噪声。按种子打乱列号。三种设计共享其他数据，只有第三种可以从差值中恢复 D。"
             "两列在三种设计中与连续目标的总体协方差均为零。", "",
             "V12 的严格对照拒绝与当前任一列绝对相关系数达到 0.95 的换入列，"
             "不检查对照跳过这项检查。观察以上结果后，另加事后对照，把候选对合成同伴和相近列"
             "一起回归，按所得标准化残差的得分判断能否通过。每组独立复核 V12 原生列集，"
             "三项对照通过独立拟合重放，仅在可能发生分歧时重算。"
             "使用相同的最终岭模型，回归为 R²，二分类为平衡准确率。该面板不计时，不参与定参或 426 组排名。", ""]
    labels = {**METHODS, "strict": "严格拒绝", "unchecked": "不检查", "partial": "先移除共同方向（事后）"}
    table(lines, ["列数", "设计", "任务", "训练相关均值", "配置", "V12 同时保留", "严格同时保留",
                  "不检查同时保留", "事后对照同时保留", "V12 对严格胜 / 平 / 负", "V12 对不检查胜 / 平 / 负",
                  "V12 对事后对照胜 / 平 / 负",
                  *(labels[a] for a in labels)], (
        [p, DESIGNS[name], task, f"{g.rho.mean():.4f}", len(g), g.both_v12.sum(), g.both_strict.sum(),
         g.both_unchecked.sum(), g.both_partial.sum(), wtl(g.score_v12-g.score_strict),
         wtl(g.score_v12-g.score_unchecked), wtl(g.score_v12-g.score_partial),
         *(f"{g['score_'+a].mean():.5f}" for a in labels)]
        for (p, name, task), g in data.groupby(["p", "design", "task"])))
    lines.extend(["[配对结果](near_pairs.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    if (len(data) != len(SEEDS)*len(WIDTHS)*len(DESIGNS)*len(small.TASKS)
            or data.duplicated(["seed", "p", "design", "task"]).any()):
        raise ValueError("Incomplete near-pair study")
    data.to_csv(folder/"near_pairs.csv", index=False)
    (folder/"near_pairs.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} new near-pair cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
