"""Evaluate V13 on the five V12 mechanism panels, separate from formal timing."""
import argparse
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.stress import GROUPS, KEY
from research.crossfit_peer import mechanism as small, wide
from research.guarded_peer import stress as designs
from research.peer_validation.report import EPS
from research.residual_peer.stability import wtl
from research.selective_peer.report import table
from research.substitute_peer import stress as sources
from research.vote_peer import near_pairs, stress as v12


ARCHIVE = Path(v12.__file__).parent / "evidence"
CHECKSUMS = {
    "stress": "0f51d95c8cf6e49560c45634e8ecd13b0350fb0c321be86e84e2cde3f3134278",
    "challenge": "5eb5d807a88eacd6e2a4e3cba8f7bec09803f23e4872e3747547a658f1966781",
    "contrast": "627d7a89b5c5bc1ecb97941b8122d5220615cddf44e4a4d9348ff0cf3cd82783",
    "mixed": "0d6e8d268642d141bb6efd29dc4459d4a1346fc457fb57418ea0110b5e9d3e46",
    "near_pairs": "ac7750c6ed3b4491723c1c13a639d549ee5d8acc03985d5d01241360813dd94a",
}
PANELS = {**v12.PANELS, "near_pairs": (192, "相近测量的差值")}
LABELS = {**sources.LABELS, "near_pairs": near_pairs.DESIGNS}
COUNTS = ("proposed", "accepted", "wide", "generated", "n_validation", "fresh", "base_swaps")
TRACK = ("v13", "v12", "v8")


def archive(panel):
    path = ARCHIVE / f"{panel}.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CHECKSUMS[panel]:
        raise ValueError(f"Changed V12 control file {path}")
    frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    if panel == "near_pairs":
        frame["copies"] = 16
    frame = frame.set_index(KEY)
    if (not frame.index.is_unique or len(frame) != PANELS[panel][0]
            or not np.isfinite(frame[["score_"+m for m in v12.METHODS]]).all().all()):
        raise ValueError(f"Missing or invalid V12 controls for {panel}")
    return frame


def cases(panel):
    if panel == "near_pairs":
        for seed, p, name, task, x, y, pair in near_pairs.tasks():
            scorer = small.scores if p == near_pairs.WIDTHS[0] else wide.scores
            yield (seed, p, task, name, 16), x, y, pair, scorer
    elif panel == "mixed":
        yield from sources.mixed()
    else:
        yield from designs.designs(panel)


def signals(panel, design, kind, arms):
    """The near-pair panel has a marked pair rather than a per-column source ID."""
    if panel == "near_pairs":
        return {"both_"+m: int(np.isin(kind, cols).all()) for m, cols in arms.items()}
    base = arms["v4"]
    stats = dict(sources.sources(panel, kind, base, arms))
    for m in TRACK:
        for key, value in designs.movement(kind, base, arms[m]).items():
            if key != "contrast_lost" or panel in ("contrast", "mixed"):
                stats[key+"_"+m] = value
    hidden = {"contrast": {3, 4}, "mixed": {5, 6}}.get(panel, set())
    if panel == "challenge" and design in ("masked", "copies"):
        hidden = {1, 2, 3, 4}
    available = hidden - designs.sources(kind[base])
    stats["hidden_available"] = len(available)
    for m, cols in arms.items():
        stats["hidden_found_"+m] = len(available & designs.sources(kind[cols]))
    return stats


def measure(panel, key, x, y, kind, score, prior):
    from research.press_peer.selector import DEFAULT_WIDE, select_v13

    seed, p, task, design, _ = key
    train = x[:small.N_TRAIN], y[:small.N_TRAIN]
    arms, _, old = v12.select(train, seed, task, p)
    chosen, info = select_v13(*train, task=task, seed=seed)
    arms["v13"] = chosen
    base, ref = arms["v4"], prior.loc[key]
    k = len(base)
    counts = {name: index(info[name]) for name in COUNTS}
    proposed, accepted, expanded, generated, rows, fresh, prior_swaps = counts.values()
    if (not len(chosen) == k == ref.k or chosen[0] < 0 or chosen[-1] >= p
            or not np.array_equal(np.unique(chosen), chosen)
            or not 0 <= accepted == len(np.setdiff1d(chosen, base)) <= proposed <= min(k, p-k)
            or not prior_swaps == old["exchanged"] == len(np.setdiff1d(arms["v12"], base))
            or not proposed == prior_swaps + generated or generated < 0
            or expanded not in (0, 1) or (expanded and (prior_swaps or p < DEFAULT_WIDE))
            or (generated and not expanded) or fresh != int(proposed > 0)
            or not 0 <= rows <= 384 or bool(proposed) != bool(rows)):
        raise ValueError(f"Invalid V13 support or proposal accounting at {key}")
    if prior_swaps:
        fixed = np.intersect1d(base, arms["v12"])
        if not np.isin(fixed, chosen).all() or not np.isin(chosen, np.union1d(base, arms["v12"])).all():
            raise ValueError(f"Replacements outside the original V12 proposals at {key}")

    stats = signals(panel, design, kind, arms)
    if panel == "near_pairs":
        stats["rho"] = np.corrcoef(train[0][:, kind].T)[0, 1]
        if abs(stats["rho"] - ref.rho) > EPS:
            raise ValueError(f"Different measurement pair at {key}")
    elif (ref.k_v1 != len(arms["v1"]) or ref.k_marginal_own != len(arms["marginal_own"])
          or ref.changed != int(not np.array_equal(arms["v12"], arms["v11"]))):
        raise ValueError(f"V12 control width or swaps differ at {key}")
    if (any(old[name] != ref[name] for name in v12.COUNTS if name in ref.index)
            or any(stats[name] != ref[name] for name in stats if name != "rho" and name in ref.index)):
        raise ValueError(f"Different V12 path or source accounting at {key}")

    values = score(x, y, {m: arms[m] for m in TRACK}, task)
    for m in v12.METHODS:
        key_score = "score_"+m
        if abs(values.setdefault(key_score, ref[key_score])-ref[key_score]) > EPS:
            raise ValueError(f"Refitted {m} differs at {key}")
    seen = {}
    for name, cols in arms.items():
        value = values["score_"+name]
        same = seen.setdefault(cols.astype(np.int64, copy=False).tobytes(), value)
        if not np.isfinite(value) or abs(value-same) > EPS:
            raise ValueError(f"Invalid score at {key}, {name}")
    return dict(zip(KEY, key), k=k, k_v1=len(arms["v1"]), k_marginal_own=len(arms["marginal_own"]),
                changed=int(not np.array_equal(chosen, arms["v12"])),
                changed_v8=int(not np.array_equal(chosen, arms["v8"])), **counts, **stats, **values)


def evaluate(panel):
    prior = archive(panel)
    data = pd.DataFrame(measure(panel, *args, prior) for args in cases(panel))
    keys = data.set_index(KEY).index
    if not keys.is_unique or len(keys) != len(prior) or len(prior.index.difference(keys)):
        raise ValueError(f"Incomplete V13 synthetic panel {panel}")
    return data


def describe(frames):
    lines = ["# V13 合成数据复测", "",
             "沿用 V12 的 1,536 组机制试验与 192 组相近测量试验。部分配置共享随机变量或样本，"
             "均独立于正式 426 组计时。每组只用 768 行训练数据选列和拟合，在另外 768 行上评分。"
             "使用带截距的岭模型，特征按训练均值和标准差缩放，惩罚系数 √768。"
             "回归报告 R²，二分类以零为阈值，报告平衡准确率。", "",
             "核对归档校验值，重建全部方法的列集，复算 V12 的路径计数及来源统计。"
             "V13、V12、V8 重新拟合，核对 V12 与 V8 的得分。其余方法使用归档分数。"
             "V1 和自主边际法各自选宽，同宽 F、随机和边际法直接使用 V4 的 K，每组随机只抽一次。"
             "逐组文件包含全部 15 种方法的得分。表内胜 / 平 / 负均以 V13 为准，绝对差不超过 10⁻¹² 计平。", ""]
    table(lines, ["数据", "组数", "对 V8 胜 / 平 / 负", "对 V12 胜 / 平 / 负", "与 V12 列集不同",
                  "V12 提案", "尝试扩展的组数", "扩展提案", "接受交换"], (
        [PANELS[name][1], len(g), wtl(g.score_v13-g.score_v8), wtl(g.score_v13-g.score_v12),
         g.changed.sum(), g.base_swaps.sum(), g.wide.sum(), g.generated.sum(), g.accepted.sum()]
        for name, g in frames.items()))
    lines.extend(["## 复核已有提案的效果", "",
                  "仅统计 V12 实际换列的配置。按相对 V4 初选的测试得分分别统计各方法胜 / 平 / 负。"
                  "末两列仅衡量 V13 是否能避免原有损失或保住原有收益。训练时没有使用测试得分。", ""])
    table(lines, ["数据", "组数", "V13 对 V4", "V12 对 V4", "V8 对 V4",
                  "V12 降分且 V13 不降 / V12 降分", "V12 升分且 V13 仍升 / V12 升分"], (
        [PANELS[name][1], len(g), *(wtl(g["score_"+m]-g.score_v4) for m in TRACK),
         f"{((old < -EPS) & (new >= -EPS)).sum()} / {(old < -EPS).sum()}",
         f"{((old > EPS) & (new > EPS)).sum()} / {(old > EPS).sum()}"]
        for name, frame in frames.items() for g in [frame[frame.base_swaps.gt(0)]]
        for old, new in [(g.score_v12-g.score_v4, g.score_v13-g.score_v4)]))
    lines.extend(["## 4,096 列的扩展搜索", "",
                  "只看尝试扩展的配置。V12 没有交换时才尝试扩展。列对数与配置数分开统计。", ""])
    table(lines, ["数据", "组数", "有提案", "接受至少一对", "提案列对", "接受列对", "对 V8 胜 / 平 / 负",
                  "对 V12 胜 / 平 / 负"], (
        [PANELS[name][1], len(g), g.generated.gt(0).sum(), g.accepted.gt(0).sum(), g.generated.sum(),
         g.accepted.sum(), wtl(g.score_v13-g.score_v8), wtl(g.score_v13-g.score_v12)]
        for name, frame in frames.items() if frame.p.eq(4096).any()
        for g in [frame[frame.p.eq(4096) & frame.wide.eq(1)]]))
    lines.extend(["## 信号与副本", "",
                  "以下均以 V4 初选为参照。失去弱源指该来源失去最后一列，找回隐藏源只计初选缺失的零边际来源。"
                  "换入与留存列同源的弱信号测量，或同一新弱源额外换入的测量，都计入重复。"
                  "混合任务中另列 B₁、B₂ 独有测量被移出的数量及 B₃、B₄ 各保留超过一列的合计数。"
                  "这些数字均为跨配置求和。", ""])
    table(lines, ["数据", "方法", "换入列", "换入噪声", "重复换入", "失去弱源", "找回隐藏源 / 可找回",
                  "移出独有 B", "保留额外副本"], (
        [PANELS[name][1], m.upper(), *(g[field+"_"+m].sum() for field in ("swaps", "noise_in", "duplicate_in", "lost")),
         f"{g['hidden_found_'+m].sum()} / {g.hidden_available.sum()}" if g.hidden_available.sum() else "—",
         g["contrast_lost_"+m].sum() if name in ("contrast", "mixed") else "—",
         g["copies_"+m].sum() if name == "mixed" else "—"]
        for name, g in frames.items() if name != "near_pairs" for m in TRACK))
    for panel, data in frames.items():
        lines.extend([f"## {PANELS[panel][1]}（{len(data):,} 组）", ""])
        if panel == "near_pairs":
            lines.extend(["第一列为 C − 0.45A。第二列相对第一列的增量分别为 0、0.24U 或 0.24(D − 0.65A)。"
                          "只有最后一种增量携带额外信号。最后一列给出三种方法同时保留两列的配置数。", ""])
        extra = ["同时保留两列 V13 / V12 / V8"] if panel == "near_pairs" else []
        table(lines, ["设计", "列数", "主信号测量列", "任务", "组数", "平均 V13", "平均 V12", "平均 V8",
                      "对 V8 胜 / 平 / 负", "对 V12 胜 / 平 / 负", *extra], (
            [LABELS[panel][d], p, copies, small.TASKS[t], len(g),
             *(f"{g['score_'+m].mean():.5f}" for m in TRACK),
             wtl(g.score_v13-g.score_v8), wtl(g.score_v13-g.score_v12),
             *([" / ".join(str(g["both_"+m].sum()) for m in TRACK)] if extra else [])]
            for (d, p, copies, t), g in data.groupby(GROUPS, sort=False)))
        lines.extend([f"[逐组记录]({panel}.csv)", ""])
    return "\n".join(lines)


def run(folder):
    frames = {}
    with threadpool_limits(1):
        for panel in PANELS:
            frames[panel] = evaluate(panel)
            print(f"Verified {panel}: {len(frames[panel])}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    for panel, data in frames.items():
        data.to_csv(folder / f"{panel}.csv", index=False)
    (folder / "stress.md").write_text(describe(frames), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
