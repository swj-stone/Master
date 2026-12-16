"""Paired replay of the V4 shared-noise experiment with adaptive and random peers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.fused_peer import mechanism as old
from research.peer_validation.report import EPS
from research.selective_peer.report import table


REFERENCE = Path(old.__file__).parent / "evidence/mechanism.csv"
KEY = ["seed", "p", "task", "noise_scale"]
LABELS = {"v4": "V4", "v5": "V5", "random_peer": "随机同伴",
          "contrast": "V4 重排", "marginal": "同宽边际"}
TASKS = {"regression": "回归", "classification": "分类"}
COUNTS = ("considered", "verified", "bounded", "accepted", "exchanged")


def designs():
    """Use the same draws and permutation order as fused_peer.mechanism.cases."""
    for seed in range(74001, 74001 + old.SEEDS):
        rng = np.random.default_rng(seed)
        data = rng.normal(size=(old.N_TRAIN + old.N_TEST, max(old.SIZES)))
        common, noise = rng.normal(size=(2, len(data)))
        pair = data[:, :2].copy()
        signal = (pair[:, 0] - pair[:, 1]) / np.sqrt(2.)
        data[:, 2:8] += .4 * signal[:, None]
        response = signal + noise
        for p in old.SIZES:
            order = rng.permutation(p)
            ids = np.flatnonzero(order < 2)
            panel = (np.arange(p) if p <= 32 else
                     np.random.default_rng([seed, 963221]).choice(p, 8, replace=False))
            visible = int(np.isin(ids, panel).sum())
            for a in old.LEVELS:
                data[:, :2] = pair + a * common[:, None]
                features = data[:, order]
                for task in TASKS:
                    y = np.where(response > 0., 1., -1.) if task == "classification" else response
                    yield (seed, p, task, a), features, y, ids, visible


def cases():
    from research.adaptive_peer.selector import select_random_peer, select_v5

    for key, features, y, ids, visible in designs():
        seed, p, task, _ = key
        args = features[:old.N_TRAIN], y[:old.N_TRAIN]
        kw = dict(task=task, seed=seed)
        base, _ = old.select_v4(*args, **kw)
        row = dict(zip(KEY, key), in_panel=visible, k=len(base))
        arms = {"v4": base, "contrast": old.select_contrast(*args, **kw)[0],
                "marginal": old.select_marginal(*args, width=len(base), **kw)[0]}
        for arm, select in (("v5", select_v5), ("random_peer", select_random_peer)):
            arms[arm], info = select(*args, **kw)
            for field in COUNTS:
                row[f"{field}_{arm}"] = int(info[field])
        row["changed"] = int(not np.array_equal(base, arms["contrast"]))
        scores = {}
        for name, cols in arms.items():
            if (len(cols) != len(base) or not 0 < len(cols) <= p or cols[0] < 0
                    or cols[-1] >= p or not np.array_equal(cols, np.unique(cols))):
                raise ValueError(f"Invalid matched support for {key}, {name}")
            # Refit once per distinct support. The selectors never see ids or test rows.
            signature = cols.astype(np.int64, copy=False).tobytes()
            if signature not in scores:
                scores[signature] = old.score(features, y, cols, task == "classification")
            row["score_" + name] = scores[signature]
            row["pair_" + name] = int(np.isin(ids, cols).all())
            if name in ("v5", "random_peer"):
                row["changed_" + name] = int(not np.array_equal(base, cols))
        yield row


def verify(data):
    ref = pd.read_csv(REFERENCE, float_precision="round_trip").set_index(KEY).sort_index()
    trial = data.set_index(KEY).sort_index()
    if len(trial) != 2304 or trial.index.has_duplicates or not trial.index.equals(ref.index):
        raise ValueError("Expected exactly the 2,304 archived configurations")
    if not np.isfinite(trial.to_numpy()).all():
        raise ValueError("Nonfinite result")
    for name in ref.columns:
        tol = EPS if name.startswith("score_") else 0.
        if not np.allclose(trial[name], ref[name], rtol=0., atol=tol):
            raise ValueError(f"V4 archive mismatch in {name}")


def comparison(g, other):
    diff = g.score_v5 - g["score_" + other]
    win, loss = int(diff.gt(EPS).sum()), int(diff.lt(-EPS).sum())
    return f"{win} / {len(g)-win-loss} / {loss}"


def markdown(data):
    lines = ["# 共享噪声下互补列的恢复", "",
             "沿用 V4 的 128 个种子、384 行训练数据和 768 行测试数据，每个任务与条件按种子配对。"
             "两列各含一个独立标准正态变量，再加入同一个标准正态噪声乘以 a。目标取两列信号之差除以 √2，再加独立单位高斯噪声。"
             "另有六个带噪代理特征。分类标签按目标正负划分。模型按训练集标准化后拟合岭回归，分类用零阈值。", "",
             "五种方法使用相同列数。随机同伴在已选列和未选列中分别置换候选列身份，保留候选结构和核验预算。两列同时进入最终模型记为成对选中。"
             "V4、V4 重排和同宽边际的成对选中标记及得分均与原始记录核对。"
             "该检验不计入原 426 组。不同条件复用种子，不能视为独立样本。", "",
             "## 成对选中次数", "",
             "每行分母为 128。新增和丢失分别统计 V5 相对 V4 新选中和不再选中的完整列对。", ""]
    groups = data.groupby(["task", "p", "noise_scale"])
    header = ["任务", "列数", "a"]
    table(lines, [*header, "K 中位数", *LABELS.values(), "新增", "丢失"], (
        [TASKS[task], p, a, f"{g.k.median():g}", *(int(g["pair_"+m].sum()) for m in LABELS),
         int(g.pair_v5.gt(g.pair_v4).sum()), int(g.pair_v5.lt(g.pair_v4).sum())]
        for (task, p, a), g in groups))
    lines.extend(["## 测试得分", "",
                  "回归报告平均 R²，分类报告平均平衡准确率。胜、平、负按同一种子下 V5 的得分差统计，绝对差不超过 10⁻¹² 计平。", ""])
    table(lines, [*header, *LABELS.values(), "对 V4 胜 / 平 / 负", "对随机同伴胜 / 平 / 负"], (
        [TASKS[task], p, a, *(f"{g['score_'+m].mean():.5f}" for m in LABELS),
         comparison(g, "v4"), comparison(g, "random_peer")] for (task, p, a), g in groups))
    lines.extend(["## V4 抽样未覆盖目标列", "",
                  "只统计 V4 的 8 个同伴未包含任一目标列的配置。恢复率分母为其中 V4 未选中完整列对的次数。"
                  "分母为零时不计算恢复率。得分差在该行所有种子上取均值。", ""])
    rows = []
    for (task, p, a), g in data.loc[data.in_panel.eq(0)].groupby(["task", "p", "noise_scale"]):
        missed = g.loc[g.pair_v4.eq(0)]
        recovery = [f"{int(missed['pair_'+m].sum())}/{len(missed)}" if len(missed) else "—"
                    for m in ("v5", "random_peer")]
        rows.append([TASKS[task], p, a, len(g), int(g.pair_v4.sum()), int(g.pair_v5.sum()),
                     *recovery, f"{(g.score_v5-g.score_v4).mean():+.5f}", comparison(g, "v4")])
    table(lines, [*header, "组数", "V4 成对", "V5 成对", "V5 恢复", "随机同伴恢复",
                  "V5 减 V4", "对 V4 胜 / 平 / 负"], rows)
    lines.append("[逐组得分、选列变化及同伴检索计数](mechanism.csv)")
    return "\n".join(lines) + "\n"


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(cases())
    verify(data)
    report = markdown(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "mechanism.csv", index=False)
    (folder / "mechanism.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
