"""Measure whether substitution frees redundant slots without losing a weak source."""
import argparse
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.conditional_dense.original_tasks.paper_splits import f_support
from research.consensus_peer import challenge
from research.consensus_peer.selector import select_v9
from research.consensus_peer.stress import GROUPS, KEY
from research.crossfit_peer import mechanism as small
from research.guarded_peer import stress as previous
from research.guarded_peer.selector import select_v10
from research.peer_validation.report import EPS
from research.residual_peer.stability import wtl
from research.selective_peer.report import table


ARCHIVE = Path(previous.__file__).parent / "evidence"
CHECKSUMS = {
    "stress": "c0b164c5b2d87b2ddb8b6b2a89707904d4a4a84e175e193331e85613b633b955",
    "challenge": "06f05dda98462afc4ea6b4391eabd8b6e89a006044f1a2bd897d931b2a57000f",
    "contrast": "f6f2b6093bf4aad6c76c79b205cecb5e385f47c021cb8631b2c25b90e666ba4a",
}
SEEDS = range(881001, 881025)
REPLICATES = {"exact": 0., "noisy": .05}
LABELS = {"stress": small.DESIGNS, "challenge": challenge.DESIGNS, "contrast": previous.LABELS,
          "mixed": {"exact": "精确副本", "noisy": "带噪副本"}}
METHODS = {"v11": "V11", **previous.METHODS}
TRACK = ("v11", *previous.TRACK)


def archive(panel):
    path = ARCHIVE / f"{panel}.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CHECKSUMS[panel]:
        raise ValueError(f"Modified V10 control file {path}")
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip").set_index(KEY)
    if not data.index.is_unique or not np.isfinite(data.filter(like="score_")).all().all():
        raise ValueError(f"Invalid V10 archive for {panel}")
    return data


def mixed():
    """Pair exact and noisy replicas while keeping two weak components irreplaceable."""
    n, p = small.N_TRAIN + small.N_TEST, 320
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 61037])
        a, b, c = rng.normal(size=(n, 1)), rng.normal(size=(n, 4)), rng.normal(size=(n, 2))
        y = a[:, 0] + .4*(b[:, 0]-b[:, 1]+b[:, 2]-b[:, 3]) + .35*c.sum(axis=1) + rng.normal(size=n)
        raw, order = rng.normal(size=(n, p)), rng.permutation(p)
        kind = np.zeros(p, dtype=int)
        kind[:6], kind[6:8], kind[8:16], kind[16:18] = -1, [1, 2], np.repeat([3, 4], 4), [5, 6]
        for design, sigma in REPLICATES.items():
            x = raw.copy()
            x[:, :6] = a + .05*raw[:, :6]
            x[:, 6:8] = a + .13*b[:, :2]
            for offset, j in ((8, 2), (12, 3)):
                x[:, offset] = a[:, 0] + .13*b[:, j]
                x[:, offset+1:offset+4] = x[:, offset:offset+1] + sigma*raw[:, offset+1:offset+4]
            x[:, 16:18] = c - .35*a
            x = x[:, order]
            for task in small.TASKS:
                target = np.where(y > 0., 1., -1.) if task == "classification" else y
                yield (seed, p, task, design, 16), x, target, kind[order], small.scores


def sources(panel, kind, base, arms):
    before = previous.sources(kind[base])
    for name, cols in arms.items():
        chosen = kind[cols]
        after = previous.sources(chosen)
        yield "weak_"+name, int((chosen > 0).sum())
        yield "distinct_"+name, len(after)
        yield "null_"+name, int((chosen == 0).sum())
        if panel in ("contrast", "mixed"):
            yield "contrast_"+name, len(after & {1, 2})
        if panel == "mixed":
            yield "copies_"+name, int(np.isin(chosen, [3, 4]).sum()) - len(after & {3, 4})
            yield "replicated_lost_"+name, len((before - after) & {3, 4})
            yield "hidden_found_"+name, len((after - before) & {5, 6})
        if name in TRACK:
            for stat, count in previous.movement(kind, base, cols).items():
                if stat != "contrast_lost" or panel in ("contrast", "mixed"):
                    yield f"{stat}_{name}", count


def measure(panel, key, x, y, kind, score, prior):
    from research.substitute_peer.selector import select_v11

    seed, p, task, _, _ = key
    train = x[:small.N_TRAIN], y[:small.N_TRAIN]
    kw = dict(task=task, seed=seed)
    arms = small.select(*train, task, seed)[0]
    base = arms["v4"]
    k = len(base)
    arms["F"] = f_support(*train, task, k)
    arms["v9"] = select_v9(*train, **kw)[0]
    arms["v10"], old = select_v10(*train, **kw)
    arms["v11"], info = select_v11(*train, **kw)
    for name, cols in arms.items():
        if (len(cols) != (p if name == "full" else k) or cols[0] < 0 or cols[-1] >= p
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid width or support at {key}, {name}")

    changed = not np.array_equal(arms["v10"], arms["v11"])
    counts = {name: index(info[name]) for name in (*previous.COUNTS, "attempted", "replaced")}
    movements = dict(sources(panel, kind, base, arms))
    row = dict(zip(KEY, key), k=k, changed=int(changed), **counts, **movements)
    if (not 0 <= row["replaced"] <= row["attempted"] <= row["adaptive"] <= row["probed"] <= 1
            or not 0 <= row["swaps_v11"] == row["exchanged"] <= row["budget"] <= min(k, p-k)
            or changed and not row["replaced"] or row["swaps_v10"] != old["exchanged"]):
        raise ValueError(f"Inconsistent exchange counts at {key}")

    if prior is None:
        row.update(score(x, y, arms, task))
    else:
        ref = prior.loc[key]
        if (k != ref.k or any(old[name] != ref[name] for name in previous.COUNTS)
                or any(value != ref[name] for name, value in movements.items() if not name.endswith("_v11"))):
            raise ValueError(f"Source movements or input parameters differ from V10 at {key}")
        scores = score(x, y, {m: arms[m] for m in ("v10", "v11")}, task)
        if abs(scores["score_v10"] - ref.score_v10) > EPS:
            raise ValueError(f"V10 score mismatch at {key}")
        row.update({f"score_{name}": ref[f"score_{name}"] for name in previous.METHODS})
        row["score_v11"] = scores["score_v11"]
    seen = {}
    for name, cols in arms.items():
        value = row["score_"+name]
        same = seen.setdefault(cols.astype(np.int64, copy=False).tobytes(), value)
        if not np.isfinite(value) or abs(value-same) > EPS:
            raise ValueError(f"Inconsistent score at {key}, {name}")
    return row


def evaluate(panel):
    prior = archive(panel) if panel in CHECKSUMS else None
    cases = previous.designs(panel) if prior is not None else mixed()
    data = pd.DataFrame(measure(panel, *args, prior) for args in cases)
    keys = data.set_index(KEY).index
    expected = (prior.index if prior is not None else
                pd.MultiIndex.from_product([SEEDS, [320], list(small.TASKS), list(REPLICATES), [16]]))
    if not keys.is_unique or len(keys) != len(expected) or len(expected.difference(keys)):
        raise ValueError(f"Incomplete panel {panel}")
    return data


def summary(lines, panel, data):
    groups = [(LABELS[panel][d], p, copies, small.TASKS[t], g)
              for (d, p, copies, t), g in data.groupby(GROUPS, sort=False)]
    table(lines, ["设计", "列数", "主信号测量列", "任务", "组数", "K 中位数", *METHODS.values(),
                  *(f"对 {METHODS[m]}" for m in TRACK[1:])], (
        [d, p, copies, task, len(g), f"{g.k.median():g}",
         *(f"{g['score_'+m].mean():.5f}" for m in METHODS),
         *(wtl(g.score_v11-g["score_"+m]) for m in TRACK[1:])]
        for d, p, copies, task, g in groups))
    if panel == "stress":
        lines.extend(["下两表按设计合并列数和任务。纯噪声组保留重复结构，所有列都与目标无关。", ""])
        subsets = [(LABELS[panel][d], "全部", g) for d, g in data.groupby("design", sort=False)]
    else:
        subsets = [(d, t, g) for d, _, _, t, g in groups]
    table(lines, ["设计", "任务", "尝试替代", "启用替代", "相对 V10 列集变化", "变化时对 V10 胜 / 平 / 负"], (
        [d, t, g.attempted.sum(), g.replaced.sum(), len(ch), wtl(ch.score_v11-ch.score_v10)]
        for d, t, g in subsets for ch in [g[g.changed.eq(1)]]))
    table(lines, ["设计", "任务", "方法", "换入列", "换入噪声", "换入弱源列", "其中重复",
                  "失去弱源", "新增弱源", "平均保留弱源数"], (
        [d, t, METHODS[m],
         *(g[f"{field}_{m}"].sum() for field in ("swaps", "noise_in", "weak_in", "duplicate_in", "lost", "found")),
         f"{g['distinct_'+m].mean():.2f}"]
        for d, t, g in subsets for m in TRACK))
    if panel in ("contrast", "mixed"):
        lines.extend(["下表统计 V4 初选中两个不可替代的 B 测量列被删除的次数。每组最多命中两列。", ""])
        table(lines, ["设计", "任务", "V4 命中 / 可选", *(METHODS[m]+" 移出" for m in TRACK)], (
            [d, t, f"{g.contrast_v4.sum()} / {2*len(g)}", *(g["contrast_lost_"+m].sum() for m in TRACK)]
            for d, t, g in subsets))
    if panel == "mixed":
        lines.extend(["B₃ 和 B₄ 各自保留的测量超过一列时，超出部分计为副本。若一个来源的全部测量都被删除，"
                      "则记为失去来源。带噪副本有可能帮助减小估计误差，副本数不能单独决定预测表现。", ""])
        table(lines, ["设计", "任务", "方法", "B₃、B₄ 副本", "失去 B₃ 或 B₄", "找回 C₁ 或 C₂"], (
            [d, t, METHODS[m], *(g[f"{name}_{m}"].sum() for name in ("copies", "replicated_lost", "hidden_found"))]
            for d, t, g in subsets for m in ("v4", *TRACK)))
    lines.extend([f"[逐组记录]({panel}.csv)", ""])


def describe(frames):
    lines = ["# V11 替代检验", "",
             "每组用 768 行训练、768 行测试。各方法先在训练行选列，按训练均值和标准差缩放后拟合带截距的岭回归，"
             "惩罚系数为 √768。回归指标为 R²，二分类按零阈值预测，报告平衡准确率。"
             "得分表按种子取平均，胜平负为 V11 减各对照，绝对差不超过 10⁻¹² 计平。"
             "所有选列方法逐组与 V4 同宽，同宽 F、随机和边际共用给定的 K。V6 均为未校正版。", "",
             "前三个面板复用 V10 存档得分，核对文件 SHA-256，重建所有列集并检查宽度、来源计数、换列记录及 V10 得分。"
             "V11 重新拟合。最后的混合面板所有方法重新拟合。相同种子下有多项条件共用样本。"
             "这些合成配置用于检验机制，不计算耗时，不纳入正式 426 组。", "",
             "换列相对 V4 初选统计，含回退路径。启用替代后仍可能没有实际换列。"
             "失去弱源表示该来源在初选中有观测，最终一列都没有保留。新增弱源要求初选没有该来源。"
             "换入的弱源列中，若已有该来源的其他测量保留，或同一新来源一次换入多列，额外的列计为重复。"
             "仅含主信号及测量噪声的列单独归类。换入量和来源变化按配置求和。", ""]
    for panel, heading, context in (
        ("stress", "重放 1,152 组信号与噪声配置",
         "128 和 512 列各 64 个种子，4,096 列 32 个种子。每个弱源只有一列，故主要观察噪声换入与弱源丢失。"),
        ("challenge", "重放 192 组互补信号配置",
         "4,096 列，24 个种子。零边际组观测 B − 0.35 A，与连续目标的总体协方差为零。"
         "重复条件再加 15 个带噪的第一弱源观测。"),
        ("contrast", "重放 96 组同向与反向配置",
         "种子 879001 至 879024。256 列中有 14 列主信号 A 的带噪观测，两列 A + 0.12 Bᵢ 和两列 Cᵢ − 0.35 A。"
         "连续目标为 A ± 0.4(B₁ + B₂) + 0.35(C₁ + C₂) 加噪声，同向取正号，反向取负号。"
         "两个 B 分别只有一个观测。两个 C 提供互补信号。"),
        ("mixed", "新增 96 组可替代与不可替代测量共存的配置",
         "种子 881001 至 881024。潜变量和原始噪声独立服从标准正态分布。320 列中，六列为 A 加标准差 0.05 的噪声。"
         "B₁ 至 B₄ 各有一列 A + 0.13 Bᵢ，其中 B₃ 和 B₄ 各另有三个精确副本或标准差 0.05 的带噪副本。"
         "两列 Cᵢ − 0.35 A 为隐藏互补信号，其余为噪声。连续目标为 A + 0.4(B₁ − B₂ + B₃ − B₄) + 0.35(C₁ + C₂) 加噪声。"
         "两种条件共用潜变量、列顺序和测试划分。即使输入完全重复，复制列也能改变岭惩罚的实际强度。"),
    ):
        lines.extend([f"## {heading}", "", context, ""])
        summary(lines, panel, frames[panel])
    return "\n".join(lines)


def run(folder):
    frames = {}
    with threadpool_limits(1):
        for panel, n in (("stress", 1152), ("challenge", 192), ("contrast", 96), ("mixed", 96)):
            frames[panel] = evaluate(panel)
            if len(frames[panel]) != n:
                raise ValueError(f"Unexpected case count for {panel}")
            print(f"Verified {panel}: {n}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    for panel, data in frames.items():
        data.to_csv(folder / f"{panel}.csv", index=False)
    (folder / "stress.md").write_text(describe(frames), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
