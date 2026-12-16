"""Replay the archived V8 synthetic designs and measure V9's anchor coverage."""
import argparse
from hashlib import sha256
from itertools import product
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer import mechanism as small, wide
from research.fast_single.selector import PEERS
from research.fused_peer.selector import select_v4
from research.peer_validation.report import EPS
from research.residual_peer.stability import wtl
from research.selective_peer.report import table


ARCHIVE = Path(small.__file__).parent / "evidence"
CHECKSUMS = {
    "mechanism": "5d08bc607f8bf39374022ac83430f065cff6f74af05cba613ca1146c67088af9",
    "wide": "d39282aa2d11106bfafdac5414e34030668108ce81c9e83942074e398ac3ddf5",
}
COUNTS = ("probed", "adaptive", "anchors", "budget", "exchanged")
KEY = ["seed", "p", "task", "design", "copies"]
GROUPS = ["design", "p", "copies", "task"]


def archive():
    frames = []
    for name, stamp in CHECKSUMS.items():
        path = ARCHIVE / f"{name}.csv"
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != stamp:
            raise ValueError(f"Changed control file {path}")
        frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
        if name == "wide":
            frame["design"] = "repeated"
        else:
            frame["copies"] = np.where(frame.design.eq("single"), 1, frame.p // 4)
        frames.append(frame)
    prior = pd.concat(frames, ignore_index=True).set_index(KEY)
    if (len(prior) != 1152 or not prior.index.is_unique
            or not np.isfinite(prior[["score_" + m for m in small.METHODS]]).all().all()):
        raise ValueError("Missing or invalid V8 controls")
    return prior


def designs():
    for seed, p in product(small.SEEDS, small.WIDTHS):
        for design, task, x, y, kind in small.designs(seed, p):
            copies = 1 if design == "single" else p // 4
            yield (seed, p, task, design, copies), x, y, kind, small.scores
    for seed in wide.SEEDS:
        for copies, task, x, y, kind in wide.designs(seed):
            yield (seed, wide.P, task, "repeated", copies), x, y, kind, wide.scores


def replay(prior):
    from research.consensus_peer.selector import select_v9

    for key, x, y, kind, score in designs():
        seed, p, task, design, copies = key
        row = prior.loc[key]
        training = x[:small.N_TRAIN], y[:small.N_TRAIN]
        base = select_v4(*training, task=task, seed=seed)[0]
        cols, info = select_v9(*training, task=task, seed=seed)
        peers = np.random.default_rng([seed, 963221]).choice(p, PEERS, replace=False)
        hits = int((kind[peers] == 1).sum())
        # The null design has repeated measurements, but no predictive source.
        if ((kind == 1).sum() != (0 if design == "null" else copies)
                or (kind == 2).sum() != row.weak_full or (kind[base] == 2).sum() != row.weak_v4
                or (p == wide.P and hits != row.proxy_peers)):
            raise ValueError(f"Archived design differs at {key}")
        if (not len(cols) == len(base) == row.k or not 0 < len(cols) <= p or cols[0] < 0
                or cols[-1] >= p or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid V9 support at {key}")
        counts = {k: index(info[k]) for k in COUNTS}
        anchors = np.asarray(info["anchor_ids"], dtype=np.int64)
        added = np.setdiff1d(cols, base, assume_unique=True)
        dropped = np.setdiff1d(base, cols, assume_unique=True)
        if (counts["probed"] not in (0, 1) or counts["adaptive"] not in (0, 1) or anchors.ndim != 1
                or not len(anchors) == len(np.unique(anchors)) == counts["anchors"]
                or not np.isin(anchors, base).all()
                or not len(added) == counts["exchanged"] <= counts["budget"] <= min(row.k, p-row.k)):
            raise ValueError(f"Invalid V9 exchange accounting at {key}")
        measured = score(x, y, {"v9": cols}, task)["score_v9"]
        if not len(added) and abs(measured - row.score_v4) > EPS:
            raise ValueError(f"V9 and archived V4 scores disagree on identical columns at {key}")
        result = dict(zip(KEY, key), k=int(row.k), proxy_peers=hits, **counts,
                      proxy_anchors=int((kind[anchors] == 1).sum()), score_v9=measured,
                      weak_v9=int((kind[cols] == 2).sum()), proxy_v9=int((kind[cols] == 1).sum()))
        for label, ids in (("added", added), ("dropped", dropped)):
            for code, source in enumerate(("noise", "proxy", "weak")):
                result[f"{source}_{label}"] = int((kind[ids] == code).sum())
        for m in small.METHODS:
            result["score_" + m] = row["score_" + m]
            result["weak_" + m] = int(row["weak_" + m])
        yield result


def labels(key):
    design, p, copies, task = key
    return [small.DESIGNS[design], p, copies, small.TASKS[task]]


def describe(data):
    heading = ["条件", "列数", "观测数", "任务"]
    lines = ["# V9 对重复观测和弱信号的识别", "",
             "复用 V8 已评测的 1,024 组常规和 128 组高维合成配置。每组 768 行训练、768 行测试。"
             "128 和 512 列使用种子 865001 至 865064，4,096 列使用 866001 至 866032。"
             "同一种子下的相关条件和分类、回归会共用样本。这里不进行耗时比较。", "",
             "按原生成器重建数据和 V4 列集，检验选宽、弱源数以及高维初始同伴命中数。"
             "重新计算 V9 的选列和预测，其余方法得分来自核对过文件校验值的 V8 归档。"
             "V6 指未校正版。模型在全部训练行上按训练均值和标准差缩放后拟合带截距的岭回归，"
             "惩罚系数为 √768。回归使用 R²，分类使用零阈值的平衡准确率。", "",
             "## 八个初始同伴都没有抽中强源代理时", "",
             "仅统计有重复强源观测和六个独立弱源的配置。观测数表示同一强源的带噪测量列数。"
             "自适应组表示成功形成自适应代表列集，其他组沿用 V6 或保留初选。"
             "命中要求该自适应代表列集至少包含一个真实代理。换列相对 V4 初选统计。"
             "得分差按漏抽的全部配置取均值，胜平负均以 V9 为准，绝对差不超过 10⁻¹² 计平。", ""]
    misses = []
    for key, g in data[data.design.eq("repeated")].groupby(GROUPS):
        a = g[g.proxy_peers.eq(0)]
        if a.empty:
            continue
        hit, changed = a.adaptive.eq(1) & a.proxy_anchors.gt(0), a.exchanged.gt(0)
        misses.append([*labels(key), f"{len(a)} / {len(g)}", a.probed.sum(), a.adaptive.sum(), hit.sum(),
                       changed.sum(), (hit & changed).sum(), a.weak_added.sum(), a.weak_dropped.sum(),
                       a.noise_added.sum(), f"{(a.score_v9 - a.score_v4).mean():+.5f}",
                       wtl(a.score_v9 - a.score_v4), wtl(a.score_v9 - a.score_unadjusted)])
    table(lines, [*heading, "漏抽 / 总组", "探测组", "自适应组", "自适应命中组", "换列组", "命中且换列组",
                  "换入弱源", "移出弱源", "换入噪声", "对 V4 平均差", "对 V4 胜 / 平 / 负",
                  "对 V6 胜 / 平 / 负"], misses)
    lines.extend(["## 全部配置的换列构成", "",
                  "弱源、代理和噪声列按生成过程标记。仅强源组没有弱源，纯噪声组的所有列均计无关。"
                  "列数按种子合计。末四列为最终保留的六个弱源列数均值。", ""])
    table(lines, [*heading, "组数", "自适应组", "自适应命中组", "自适应换列组", "换列组", "总换入", "弱源换入", "弱源移出",
                  "代理换入", "噪声换入", "噪声移出", "V4", "V6", "V8", "V9"], (
        [*labels(key), len(g), g.adaptive.sum(), (g.adaptive.eq(1) & g.proxy_anchors.gt(0)).sum(),
         (g.adaptive.eq(1) & g.exchanged.gt(0)).sum(), g.exchanged.gt(0).sum(), g.exchanged.sum(),
         g.weak_added.sum(), g.weak_dropped.sum(), g.proxy_added.sum(), g.noise_added.sum(),
         g.noise_dropped.sum(), *(f"{g['weak_'+m].mean():.2f}" for m in ("v4", "unadjusted", "v8", "v9"))]
        for key, g in data.groupby(GROUPS)))
    lines.extend(["## 全部配置的平均测试得分", "",
                  "同宽边际法和随机选列使用给定的 K。各行包含未换列的配置。", ""])
    table(lines, [*heading, "K 中位数", "V9", *small.METHODS.values(), "对 V4 胜 / 平 / 负",
                  "对 V6 胜 / 平 / 负", "对 V8 胜 / 平 / 负"], (
        [*labels(key), f"{g.k.median():g}", f"{g.score_v9.mean():.5f}",
         *(f"{g['score_'+m].mean():.5f}" for m in small.METHODS),
         *(wtl(g.score_v9 - g['score_'+m]) for m in ("v4", "unadjusted", "v8"))]
        for key, g in data.groupby(GROUPS)))
    lines.extend(["[逐组记录](stress.csv)", ""])
    return "\n".join(lines)


def run(folder):
    prior = archive()
    with threadpool_limits(1):
        data = pd.DataFrame(replay(prior))
    keys = data.set_index(KEY).index
    if not keys.is_unique or len(keys) != len(prior) or len(prior.index.difference(keys)):
        raise ValueError("Incomplete replay")
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "stress.csv", index=False)
    (folder / "stress.md").write_text(describe(data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
