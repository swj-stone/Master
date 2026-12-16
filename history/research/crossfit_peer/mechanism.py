"""Paired synthetic tests of training-only exchange validation, separate from timing."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from research.fast_single.selector import ROWS
from research.fused_peer.selector import select_v4
from research.innovation_peer.selector import select_v7
from research.peer_validation.report import EPS
from research.residual_peer.mechanism import TASKS
from research.residual_peer.selector import select_unadjusted
from research.selective_peer.report import table
from research.selective_peer.selector import select_marginal


SEEDS, WIDTHS = range(865001, 865065), (128, 512)
N_TRAIN, N_TEST = 768, 768
DESIGNS = {"repeated": "重复加弱源", "single": "单列加弱源", "strong": "仅强源", "null": "纯噪声"}
METHODS = {"v4": "V4", "unadjusted": "V6 未校正", "v7": "V7", "v8": "V8",
           "marginal": "同宽边际", "random": "同宽随机", "full": "全特征"}


def designs(seed, p):
    """Share latent draws and order across controls. Train and test rows are iid."""
    rng = np.random.default_rng([seed, p, 81529])
    z = rng.normal(size=(N_TRAIN + N_TEST, 7))
    noise = rng.normal(size=len(z))
    strong = z[:, 0] + noise
    mixed = strong + .35 * z[:, 1:].sum(axis=1)
    features = rng.normal(size=(len(z), p))
    features[:, :6] = z[:, 1:]
    order = rng.permutation(p)
    responses = {"repeated": mixed, "strong": strong, "null": noise, "single": mixed}
    for count in (p // 4, 1):
        x = features.copy()
        x[:, 6:6+count] = z[:, :1] + .1 * features[:, 6:6+count]
        x = x[:, order]
        ids = np.zeros(p, dtype=np.int8)
        ids[6:6+count] = 1
        for design, response in responses.items():
            if (design == "single") != (count == 1):
                continue
            # 0 irrelevant, 1 noisy observation of the strong source, 2 weak source.
            kind = ids.copy()
            if design == "null":
                kind.fill(0)
            if design in ("repeated", "single"):
                kind[:6] = 2
            for task in TASKS:
                y = np.where(response > 0., 1., -1.) if task == "classification" else response
                yield design, task, x, y, kind[order]


def select(x, y, task, seed):
    from research.crossfit_peer.selector import select_v8

    kw = dict(task=task, seed=seed)
    base = select_v4(x, y, **kw)[0]
    unadjusted, old = select_unadjusted(x, y, **kw)
    selected, info = select_v8(x, y, **kw)
    p, k = x.shape[1], len(base)
    arms = dict(v4=base, unadjusted=unadjusted, v7=select_v7(x, y, **kw)[0], v8=selected,
                marginal=select_marginal(x, y, width=k, **kw)[0],
                random=np.sort(np.random.default_rng(seed).permutation(p)[:k]), full=np.arange(p))
    for name, cols in arms.items():
        if (len(cols) != (p if name == "full" else k) or not 0 < k <= p or cols[0] < 0
                or cols[-1] >= p or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid support at {seed}, {p}, {task}, {name}")
    proposed = np.setdiff1d(unadjusted, base)
    accepted = np.setdiff1d(selected, base)
    counts = {key: int(info[key]) for key in ("proposed", "checked", "accepted", "rejected", "n_validation")}
    if (not len(proposed) == old["exchanged"] == counts["proposed"]
            or not len(accepted) == counts["accepted"] <= counts["checked"] <= len(proposed)
            or counts["checked"] - len(accepted) != counts["rejected"]
            or not 0 <= counts["n_validation"] <= len(y) - ROWS
            or (counts["checked"] and not counts["n_validation"])
            or not np.isin(accepted, proposed).all()
            or not np.isin(np.intersect1d(base, unadjusted), selected).all()):
        raise ValueError(f"Invalid V8 validation accounting at {seed}, {p}, {task}")
    return arms, counts, proposed, accepted


def scores(x, y, arms, task):
    """Same ridge rule as the V6 controls, refitted on all 768 training rows."""
    train, target = x[:N_TRAIN], y[:N_TRAIN]
    z = (x - train.mean(axis=0)) / train.std(axis=0)
    mean = target.mean()
    gram = z[:N_TRAIN].T @ z[:N_TRAIN]
    gram.flat[::len(gram)+1] += np.sqrt(N_TRAIN)
    rhs = z[:N_TRAIN].T @ (target - mean)
    truth = y[N_TRAIN:]
    cache, result = {}, {}
    for name, cols in arms.items():
        key = cols.astype(np.int64, copy=False).tobytes()
        if key not in cache:
            beta = solve(gram[np.ix_(cols, cols)], rhs[cols], assume_a="pos")
            pred = z[N_TRAIN:, cols] @ beta + mean
            if task == "classification":
                score = .5 * ((pred[truth > 0] > 0).mean() + (pred[truth < 0] <= 0).mean())
            else:
                score = 1 - ((truth-pred)**2).sum() / ((truth-truth.mean())**2).sum()
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite score for {name}")
            cache[key] = score
        result["score_"+name] = cache[key]
    return result


def cases():
    for seed, p in product(SEEDS, WIDTHS):
        for design, task, x, y, kind in designs(seed, p):
            arms, counts, proposed, accepted = select(x[:N_TRAIN], y[:N_TRAIN], task, seed)
            row = dict(seed=seed, p=p, task=task, design=design, k=len(arms["v4"]), **counts)
            for name, cols in (("proposed", proposed), ("accepted", accepted)):
                row["weak_"+name] = int((kind[cols] == 2).sum())
                row["noise_"+name] = int((kind[cols] == 0).sum())
            for name, cols in arms.items():
                row["weak_"+name] = int((kind[cols] == 2).sum())
            yield {**row, **scores(x, y, arms, task)}


def describe(data):
    lines = ["# V8 对换列建议的复核", "",
             f"共 {len(data):,} 组，使用种子 {SEEDS.start} 至 {SEEDS.stop-1}。每组 768 行训练，另有 768 行独立测试。"
             "回归和分类共用样本。各选择器只接触训练数据，使用相同列数 K。V6 指未校正版。"
             "表中每行按 64 个种子统计，绝对得分差不超过 10⁻¹² 计平。此实验独立于 426 组计时。", "",
             "一个强源和六个弱源均为独立标准正态变量。强源有 p/4 列带噪观测，单列对照只保留一列。"
             "观测噪声标准差为 0.1。六个弱源各直接观测一列，其余为无关标准正态特征。"
             "前两类响应为强源加 0.35 倍弱源总和，再加独立单位正态噪声。仅强源组去掉弱源项，纯噪声组只用响应噪声。"
             "这两组仍含重复观测。相同种子和列数共享潜变量、噪声与列序，列序随机打乱。", "",
             "分类按响应正负生成标签。各列按训练均值和标准差变换，以全部训练行拟合带截距的岭模型，惩罚系数为 √768。"
             "回归用 R²，分类用零阈值下的平衡准确率。下表给出平均分和 V8 相对 V6 的变化。", ""]
    head = ["条件", "任务", "列数"]
    results, decisions, coverage = [], [], []
    for (design, task, p), g in data.groupby(["design", "task", "p"], sort=False):
        key = [DESIGNS[design], TASKS[task], p]
        old, new = g.score_unadjusted - g.score_v4, g.score_v8 - g.score_v4
        diff = new - old
        up, down = (diff > EPS).sum(), (diff < -EPS).sum()
        results.append([*key, f"{g.k.median():g}", *(f"{g['score_'+m].mean():.4f}" for m in METHODS),
                        f"{diff.mean():+.4f}", f"{up} / {len(g)-up-down} / {down}"])
        good, bad = old.gt(EPS), old.lt(-EPS)
        decisions.append([*key, g.proposed.gt(0).sum(), g.accepted.gt(0).sum(),
                          good.sum(), (good & new.gt(EPS)).sum(), (good & diff.ge(-EPS)).sum(),
                          bad.sum(), (bad & diff.gt(EPS)).sum(), (bad & new.ge(-EPS)).sum()])
        coverage.append([*key, g.proposed.sum(), g.checked.sum(), g.accepted.sum(),
                         g.weak_proposed.sum(), g.weak_accepted.sum(), g.noise_proposed.sum(),
                         g.noise_accepted.sum(), *(f"{g['weak_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v8"))])
    table(lines, [*head, "K 中位数", *METHODS.values(), "Δ 对 V6", "胜 / 平 / 负"], results)
    lines.extend(["## 原有收益与损失", "",
                  "按整组测试得分与 V4 比较。V6 有益时，保正指 V8 仍优于 V4，保全指 V8 至少达到 V6。"
                  "V6 有害时，减损指 V8 优于 V6，恢复指 V8 至少达到 V4。"
                  "每组可能交换多列，不能把分差归因于某一列。测试分组只用于事后描述。", ""])
    table(lines, [*head, "V6 换列组", "V8 换列组", "V6 有益", "保正", "保全", "V6 有害", "减损", "恢复"], decisions)
    lines.extend(["## 换入列的真实来源", "",
                  "列数为 64 个种子的合计。弱源与无关列按生成过程标记，强源的带噪观测单独构成其余列。"
                  "末三列为最终保留的有效弱源数均值，仅强源和纯噪声组均为零。", ""])
    table(lines, [*head, "建议", "复核", "接受", "弱源建议", "弱源接受", "无关建议", "无关接受",
                  "弱源 V4", "弱源 V6", "弱源 V8"], coverage)
    lines.extend(["[逐配置记录](mechanism.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(cases())
    keys = ["seed", "p", "task", "design"]
    expected = set(product(SEEDS, WIDTHS, TASKS, DESIGNS))
    if len(data) != len(expected) or set(data[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete or duplicated synthetic cases")
    if not data.weak_full.eq(6 * data.design.isin(["repeated", "single"])).all():
        raise ValueError("Inconsistent ground truth")
    report = describe(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "mechanism.csv", index=False)
    (folder / "mechanism.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
