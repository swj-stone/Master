"""Replay V6's proxy controls, then test three unequal groups of noisy measurements."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.peer_validation.report import EPS
from research.residual_peer import mechanism as old
from research.selective_peer.report import table
from research.selective_peer.selector import select_marginal


SEEDS = range(864001, 864065)
WIDTHS = (256, 1024)
METHODS = {"v4": "V4", "unadjusted": "V6 未校正", "v6": "V6 校正", "v7": "V7",
           "marginal": "同宽边际", "random": "同宽随机", "full": "全特征"}
KEY = ["seed", "p", "task", "signal", "proxies"]


def multigroup(seed, p):
    """Three repeated sources, four singletons, and independent nuisance columns."""
    rng = np.random.default_rng([seed, p, 30417])
    z = rng.normal(size=(old.N_TRAIN + old.N_TEST, 7))
    response = z @ [1., -.7, .5, .35, -.3, .25, -.2] + rng.normal(size=len(z))
    x = rng.normal(size=(len(z), p))
    x[:, :4] = z[:, 3:]
    groups = np.repeat(np.arange(3), [p // 8, p // 16, p // 16])
    for j in range(3):
        cols = 4 + np.flatnonzero(groups == j)
        x[:, cols] = z[:, j:j+1] + np.linspace(.05, .55, len(cols)) * x[:, cols]
    order = rng.permutation(p)
    features = x[:, order]
    for task in old.TASKS:
        target = np.where(response > 0., 1., -1.) if task == "classification" else response
        yield features, target, task, order, groups


def evaluate(seed, x, y, task, order, groups, signal=True):
    from research.innovation_peer.selector import select_v7

    p = x.shape[1]
    train, kw, arms, info = old.select(x, y, task, seed)
    k = info["k"]
    cols, details = select_v7(*train, **kw)
    n = np.setdiff1d(cols, arms["v4"]).size
    if (n != details["exchanged"] or not n <= details["budget"] <= min(k, p-k)
            or details["activated"] not in (0, 1) or (n and not details["activated"])):
        raise ValueError(f"V7 exchange mismatch at {seed}, {task}, {p}")
    arms["v7"] = cols
    arms["marginal"] = select_marginal(*train, width=k, **kw)[0]
    arms["random"] = np.sort(np.random.default_rng(seed).permutation(p)[:k])
    arms["full"] = np.arange(p)
    row = dict(seed=seed, p=p, task=task, signal=signal, proxies=len(groups), **info)
    for field in ("activated", "budget", "exchanged", "anchors", "updates"):
        row[f"{field}_v7"] = int(details[field])
    row["changed_vs_unadjusted"] = int(not np.array_equal(cols, arms["unadjusted"]))
    row.update(old.scores(x, y, task, arms))
    weak_count = 7 - len(np.unique(groups))
    for name, selected in arms.items():
        ids = order[selected]
        weak = int((ids < weak_count).sum()) if signal else 0
        copies = ids[(ids >= weak_count) & (ids < weak_count + len(groups))] - weak_count
        represented = len(np.unique(groups[copies])) if signal else 0
        row[f"weak_{name}"] = weak
        row[f"proxies_{name}"] = len(copies)
        row[f"blocks_{name}"] = represented
        row[f"sources_{name}"] = weak + represented
    return row


def replay():
    for seed in old.SEEDS:
        for p in old.WIDTHS:
            for x, y, task, signal, proxies, order in old.designs(seed, p):
                yield evaluate(seed, x, y, task, order, np.zeros(proxies, dtype=int), signal)


def challenge():
    for seed in SEEDS:
        for p in WIDTHS:
            for x, y, task, order, groups in multigroup(seed, p):
                yield evaluate(seed, x, y, task, order, groups)


def verify(data, extra):
    path = Path(old.__file__).parent / "evidence/mechanism.csv"
    archive = pd.read_csv(path, float_precision="round_trip").set_index(KEY).sort_index()
    trial = data.set_index(KEY).sort_index()
    if len(trial) != 1536 or not trial.index.is_unique or not archive.index.equals(trial.index):
        raise ValueError("Incomplete or misaligned V6 replay")
    for field in archive.columns:
        if not np.allclose(archive[field], trial[field], rtol=0., atol=EPS):
            raise ValueError(f"V6 archive mismatch in {field}")
    expected = {(s, p, t) for s in SEEDS for p in WIDTHS for t in old.TASKS}
    keys = set(extra[["seed", "p", "task"]].itertuples(index=False, name=None))
    if len(extra) != len(expected) or keys != expected:
        raise ValueError("Incomplete multigroup experiment")
    for frame in (data, extra):
        if not frame.sources_full.eq(7 * frame.signal).all():
            raise ValueError("Bad ground truth")
        for name in METHODS:
            if not frame["sources_"+name].between(0, 7 * frame.signal).all():
                raise ValueError(f"Inconsistent source counts for {name}")


def comparison(g, other):
    d = g.score_v7 - g["score_"+other]
    up, down = int((d > EPS).sum()), int((d < -EPS).sum())
    return f"{up} / {len(g)-up-down} / {down}"


def describe(data, extra):
    lines = ["# V7 对重复代理及独立弱信号的选择", "",
             "先复测 V6 的 1,536 组，再用独立种子检查 256 组多源数据。各配置有 384 行训练数据和 768 行独立测试数据。"
             "列顺序随机。分类标签取连续响应的正负。选择器只接触训练数据，所有选列方法均与 V4 同宽。"
             "V6 未校正是首要对照。同宽边际和同宽随机直接使用 V4 的 K。", "",
             "按训练均值与标准差缩放列，拟合带截距的岭模型，惩罚系数为 √384。"
             "回归用 R²，分类用零阈值下的平衡准确率。每行是同一条件的 64 个种子，得分为均值。"
             "胜平负按 V7 减对照逐种子统计，差值绝对值不超过 10⁻¹² 计平。不同条件可共用样本。"
             "下表仅检验预测和选列，独立于 426 组正式计时。", "",
             "## 多源代理实验", "",
             "种子 864001 至 864064。七个独立标准正态源按顺序乘以 1、−0.7、0.5、0.35、−0.3、0.25、−0.2，"
             "求和后加入独立标准正态噪声作为连续响应。前三个源各有 p/8、p/16、p/16 列代理。"
             "每列代理等于对应源加独立正态测量噪声，组内噪声标准差从 0.05 至 0.55 等距变化。"
             "后四个弱源各直接观测一列，剩下的列为独立标准正态噪声。", ""]
    settings = [("多源", extra), ("复测", data)]
    comparisons = []
    for label, frame in settings:
        if label == "复测":
            lines.extend(["## V6 代理实验复测", "",
                          "沿用 862001 至 862064 的种子及原生成器。一个强源有 1 或 p/4 列代理，测量噪声标准差为 0.1。"
                          "另六个独立弱源各直接观测一列。有信号时，响应为强源加六个弱源之和的 0.35 倍，再加单位正态噪声。"
                          "无信号时只使用噪声。V6 存档中的各方法得分、列数、计数及信号覆盖均已逐项核对。", ""])
        head = ["任务", "列数", "代理列", "信号"]
        scores, coverage, blocks = [], [], []
        for (task, p, copies, signal), g in frame.groupby(["task", "p", "proxies", "signal"], sort=False):
            key = [old.TASKS[task], p, copies, "有" if signal else "无"]
            d = g.score_v7 - g.score_unadjusted
            scores.append([*key, f"{g.k.median():g}", *(f"{g['score_'+m].mean():.4f}" for m in METHODS),
                           f"{d.mean():+.4f}", comparison(g, "unadjusted")])
            comparisons.append([label, *key, int(g.activated_v7.sum()), int(g.exchanged_v7.gt(0).sum()),
                                int(g.changed_vs_unadjusted.sum()), f"{g.exchanged_v7.mean():.2f}",
                                f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}",
                                comparison(g, "v4"), comparison(g, "v6")])
            if signal:
                coverage.append([*key[:3], *(f"{g['sources_'+m].mean():.2f}" for m in METHODS),
                                 *(f"{g['weak_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v6", "v7"))])
                if label == "多源":
                    blocks.append([*key[:2], *(int(g["blocks_"+m].eq(3).sum()) for m in METHODS),
                                   *(int(g["sources_"+m].eq(7).sum()) for m in ("unadjusted", "v7"))])
        table(lines, [*head, "K 中位数", *METHODS.values(), "Δ 对未校正", "对未校正胜 / 平 / 负"], scores)
        lines.extend(["有信号配置中，每个源选中任一观测列即计一次。前七个方法列是平均覆盖源数，上限为 7。"
                      "后四列单独统计弱源的平均覆盖数。", ""])
        table(lines, [*head[:3], *METHODS.values(), "弱源 V4", "弱源未校正", "弱源校正", "弱源 V7"], coverage)
        if blocks:
            lines.extend(["同时覆盖三个代理组的次数，各行分母为 64。最后两列要求四个弱源也全部选中。", ""])
            table(lines, [*head[:2], *METHODS.values(), "全部七源未校正", "全部七源 V7"], blocks)
    lines.extend(["## 激活、换列和得分变化", "",
                  "激活为 V7 启动后续计算的次数。换列次数分别以 V4 和 V6 未校正为参照。"
                  "平均换入列数相对 V4，包含未换列种子。增减至少 0.02 的次数以 V6 未校正为参照。", ""])
    table(lines, ["实验", *head, "激活", "换列对 V4", "换列对未校正", "平均换入", "增 / 降至少 0.02",
                  "对 V4 胜 / 平 / 负", "对校正胜 / 平 / 负"], comparisons)
    lines.extend(["[多源逐组记录](multigroup.csv) · [V6 复测逐组记录](mechanism.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(replay())
        extra = pd.DataFrame(challenge())
    verify(data, extra)
    report = describe(data, extra)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "mechanism.csv", index=False)
    extra.to_csv(folder / "multigroup.csv", index=False)
    (folder / "mechanism.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
