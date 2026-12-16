"""Paired redundancy controls on fresh seeds and a replay of V5's strong-noise pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.adaptive_peer import mechanism as replay
from research.adaptive_peer.selector import select_v5
from research.fused_peer.mechanism import N_TEST, N_TRAIN, score
from research.fused_peer.selector import select_v4
from research.peer_validation.report import EPS
from research.selective_peer.report import table
from research.selective_peer.selector import select_marginal


SEEDS = range(862001, 862065)
WIDTHS = (64, 256, 512)
TASKS = {"regression": "回归", "classification": "分类"}
METHODS = {"v4": "V4", "unadjusted": "未校正", "v6": "V6",
           "marginal": "同宽边际", "random": "同宽随机", "full": "全特征"}


def designs(seed, p):
    """Pair proxy and null controls by keeping rows, column order and noise fixed."""
    rng = np.random.default_rng([seed, 90269])
    sources = rng.normal(size=(N_TRAIN + N_TEST, 7))
    noise = rng.normal(size=len(sources))
    y = sources[:, 0] + .35 * sources[:, 1:].sum(axis=1) + noise
    independent = rng.normal(size=(len(y), p))
    independent[:, :6] = sources[:, 1:]
    order = rng.permutation(p)
    for proxies in (p // 4, 1):
        x = independent.copy()
        x[:, 6:6+proxies] = sources[:, :1] + .1 * independent[:, 6:6+proxies]
        features = x[:, order]
        for signal in (True, False):
            response = y if signal else noise
            for task in TASKS:
                target = np.where(response > 0., 1., -1.) if task == "classification" else response
                yield features, target, task, signal, proxies, order


def select(features, y, task, seed):
    from research.residual_peer.selector import select_unadjusted, select_v6

    train = (features[:N_TRAIN], y[:N_TRAIN])
    kw = dict(task=task, seed=seed)
    base, _ = select_v4(*train, **kw)
    arms, counts = {"v4": base}, {"k": len(base)}
    for name, fn in (("v6", select_v6), ("unadjusted", select_unadjusted)):
        cols, info = fn(*train, **kw)
        n = np.setdiff1d(cols, base).size
        if n != info["exchanged"] or n > info["budget"] or (n and not info["activated"]):
            raise ValueError(f"Exchange accounting failed for {seed}, {task}, {name}")
        arms[name] = cols
        suffix = "" if name == "v6" else "_unadjusted"
        for field in ("activated", "budget", "exchanged"):
            counts[field + suffix] = int(info[field])
    return train, kw, arms, counts


def scores(features, y, task, arms):
    """Catch width or indexing errors and refit each distinct support just once."""
    p, k = features.shape[1], len(arms["v4"])
    results, cache = {}, {}
    for name, cols in arms.items():
        expected = p if name == "full" else k
        if (not 0 < len(cols) == expected <= p or cols[0] < 0 or cols[-1] >= p
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid selection for {name}")
        key = cols.astype(np.int64, copy=False).tobytes()
        if key not in cache:
            cache[key] = score(features, y, cols, task == "classification")
        if not np.isfinite(cache[key]):
            raise ValueError(f"Nonfinite score for {name}")
        results["score_" + name] = cache[key]
    return results


def cases():
    for seed in SEEDS:
        for p in WIDTHS:
            for x, y, task, signal, proxies, order in designs(seed, p):
                train, kw, arms, info = select(x, y, task, seed)
                k = info["k"]
                arms["marginal"] = select_marginal(*train, width=k, **kw)[0]
                arms["random"] = np.sort(np.random.default_rng(seed).permutation(p)[:k])
                arms["full"] = np.arange(p)
                row = dict(seed=seed, p=p, task=task, signal=signal, proxies=proxies, **info)
                row.update(scores(x, y, task, arms))
                for name, cols in arms.items():
                    original = order[cols]
                    weak = int((original < 6).sum()) if signal else 0
                    copies = int(((original >= 6) & (original < 6 + proxies)).sum())
                    row["weak_" + name] = weak
                    row["proxies_" + name] = copies
                    row["sources_" + name] = weak + int(signal and copies > 0)
                yield row


def recoveries():
    for key, x, y, ids, visible in replay.designs():
        seed, p, task, strength = key
        if p != 512 or strength != 4:
            continue
        train, kw, arms, info = select(x, y, task, seed)
        arms["v5"] = select_v5(*train, **kw)[0]
        row = dict(zip(replay.KEY, key), in_panel=visible, **info)
        row.update(scores(x, y, task, arms))
        for name, cols in arms.items():
            row["pair_" + name] = int(np.isin(ids, cols).all())
        yield row


def verify(data, pairs):
    keys = ["seed", "p", "task", "signal", "proxies"]
    expected = {(s, p, t, signal, n) for s in SEEDS for p in WIDTHS for t in TASKS
                for signal in (True, False) for n in (1, p // 4)}
    if len(data) != len(expected) or set(data[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete redundancy controls")
    if not data.sources_full.eq(7 * data.signal).all():
        raise ValueError("Bad ground truth")
    path = Path(replay.__file__).parent / "evidence/mechanism.csv"
    old = pd.read_csv(path, float_precision="round_trip")
    ref = old.loc[old.p.eq(512) & old.noise_scale.eq(4)].set_index(replay.KEY).sort_index()
    trial = pairs.set_index(replay.KEY).sort_index()
    if len(trial) != 256 or trial.index.has_duplicates or not trial.index.equals(ref.index):
        raise ValueError("Expected the 256 strong shared-noise configurations")
    for field in ("k", "in_panel", "pair_v4", "pair_v5", "score_v4", "score_v5"):
        if not np.allclose(trial[field], ref[field], rtol=0., atol=EPS):
            raise ValueError(f"V5 archive mismatch in {field}")


def comparison(g, other):
    diff = g.score_v6 - g["score_" + other]
    wins, losses = int((diff > EPS).sum()), int((diff < -EPS).sum())
    return f"{wins} / {len(g)-wins-losses} / {losses}"


def describe(data, pairs):
    lines = ["# V6 的冗余代理检验与互补列复测", "",
             "种子 861001 至 861064 用于开发。观察到初版在 512 列时过度换列后，V6 将保留原有列的权重乘以 "
             "2 ln(1 + p − K)。未校正对照保留初版权重。两种规则在同一批新种子上重跑，开发批次不进入下表。", "",
             f"新增 {len(data):,} 组，使用 {SEEDS.start} 至 {SEEDS.stop-1} 共 {len(SEEDS)} 个种子。"
             "每组训练 384 行，另抽 768 行测试。七个独立标准正态源中，一个强源以加性标准差 0.1 的独立噪声观测，"
             "另六个弱源各观测一列。冗余组给强源 p/4 列代理，单代理组只保留其中一列，其余位置由无关标准正态噪声填充。"
             "所有列随机排列。回归目标为强源加六个弱源之和乘 0.35，再加独立标准正态噪声。无信号对照只用这项噪声为目标。"
             "分类按目标正负划分。相同种子与列数下复用潜在源、列序及噪声。", "",
             "以训练均值和标准差处理特征后，拟合含截距、惩罚系数为 √384 的岭模型。"
             "分类得分为零阈值下的平衡准确率，回归得分为 R²。"
             "V4、未校正版与 V6 独立确定 K，程序检查其相等。同宽边际与同宽随机使用这个 K。"
             "测试标签只用于评分。下列实验单独报告，不计入 426 组实测。", "",
             "## 测试分数与换列", "",
             "每行按 64 个配对种子统计。换列指 V6 相对 V4 的最终列集改变。各得分和差值取均值，"
             "同一条件内的 Δ 为 V6 减 V4。绝对差不超过 10⁻¹² 计平。", ""]
    common = ["任务", "列数", "强源观测", "信号"]
    rows, exchanges, coverage = [], [], []
    for (task, p, proxies, signal), g in data.groupby(["task", "p", "proxies", "signal"], sort=False):
        key = [TASKS[task], p, proxies, "有" if signal else "无"]
        rows.append([*key, f"{g.k.median():g}", int(g.activated.sum()), int(g.exchanged.gt(0).sum()),
                     *(f"{g['score_'+m].mean():.4f}" for m in METHODS),
                     f"{(g.score_v6-g.score_v4).mean():+.4f}", comparison(g, "v4")])
        exchanges.append([*key, int(g.exchanged_unadjusted.gt(0).sum()), int(g.exchanged.gt(0).sum()),
                          f"{g.exchanged_unadjusted.mean():.2f}", f"{g.exchanged.mean():.2f}",
                          f"{(g.score_v6-g.score_unadjusted).mean():+.4f}", comparison(g, "unadjusted")])
        if signal:
            coverage.append([*key[:3], *(f"{g['sources_'+m].mean():.2f}" for m in METHODS),
                             *(f"{g['weak_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v6")),
                             *(f"{g['proxies_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v6"))])
    table(lines, [*common, "K 中位数", "激活", "换列", *METHODS.values(), "Δ", "对 V4 胜 / 平 / 负"], rows)
    lines.extend(["## 换列校正的影响", "",
                  "两版的换列组数和换入列数均相对 V4 统计。平均换入列数含未换列的种子。"
                  "分数差与胜平负比较 V6 和未校正版。", ""])
    table(lines, [*common, "未校正换列组数", "V6 换列组数", "未校正平均换入", "V6 平均换入",
                  "V6 减未校正", "胜 / 平 / 负"], exchanges)
    lines.extend(["## 真实信号覆盖", "",
                  "仅统计有信号的配置。前六个方法列记录平均覆盖的独立源数，最多为 7。"
                  "选中任意数量的强源代理只计一个源。最后六列记录选中的弱源列和强源代理列的平均数量。", ""])
    table(lines, [*common[:3], *METHODS.values(), "弱源 V4", "弱源未校正", "弱源 V6",
                  "代理 V4", "代理未校正", "代理 V6"], coverage)
    lines.extend(["## 共享噪声条件的复测", "",
                  "复用 V5 原有 128 个种子，每个任务取 512 列、共享噪声系数 4。两列信号相减可消除共同噪声。"
                  "成对指两列均被选中。V4、V5 的列数、成对标记和测试分数与归档逐项核对。", ""])
    versions = ("v4", "v5", "unadjusted", "v6")
    table(lines, ["任务", "组数", "成对 V4", "成对 V5", "成对未校正", "成对 V6",
                  "得分 V4", "得分 V5", "得分未校正", "得分 V6",
                  "对 V4 胜 / 平 / 负", "对 V5 胜 / 平 / 负"], (
        [TASKS[t], len(g), *(int(g["pair_"+m].sum()) for m in versions),
         *(f"{g['score_'+m].mean():.5f}" for m in versions), comparison(g, "v4"), comparison(g, "v5")]
        for t, g in pairs.groupby("task")))
    lines.extend(["[新增代理实验](mechanism.csv) · [共享噪声复测](recovery.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(cases())
        pairs = pd.DataFrame(recoveries())
    verify(data, pairs)
    text = describe(data, pairs)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "mechanism.csv", index=False)
    pairs.to_csv(folder / "recovery.csv", index=False)
    (folder / "mechanism.md").write_text(text, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
