"""Replay V11's four synthetic panels and measure source recovery, loss and duplication."""
import argparse
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.conditional_dense.original_tasks.paper_splits import f_support
from research.consensus_peer.selector import select_v9
from research.consensus_peer.stress import GROUPS, KEY
from research.crossfit_peer import mechanism as small
from research.fast_single.selector import select_fast
from research.guarded_peer import stress as original
from research.guarded_peer.selector import select_v10
from research.peer_validation.report import EPS
from research.residual_peer.stability import wtl
from research.selective_peer.report import table
from research.selective_peer.selector import select_marginal
from research.substitute_peer import stress as previous
from research.substitute_peer.selector import select_v11


ARCHIVE = Path(previous.__file__).parent / "evidence"
CHECKSUMS = {
    "stress": "baa3fe7154de162915354c94f9085ad989f249ad3e3be204ac27a510975dfffc",
    "challenge": "598392f76b35840879e28359aca5b3b4faae00e6467a224a1734e31d656307dd",
    "contrast": "d7f8a89691d50c0897223b7c74f83bf42bfee8e472601fa39655c50702c9599e",
    "mixed": "4f81fc3048404affd9077284854bf99e0855e98d6ba931d5477004fd019c9bdb",
}
METHODS = {"v12": "V12", **previous.METHODS, "v1": "V1", "marginal_own": "自主边际"}
TRACK = ("v12", *previous.TRACK)
OLD_COUNTS = (*original.COUNTS, "attempted", "replaced")
COUNTS = (*OLD_COUNTS, "checked", "blocked")
PANELS = {
    "stress": (1152, "信号与噪声"),
    "challenge": (192, "高维互补信号"),
    "contrast": (96, "同向与反向信号"),
    "mixed": (96, "独有测量与重复测量共存"),
}


def archive(panel):
    path = ARCHIVE / f"{panel}.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CHECKSUMS[panel]:
        raise ValueError(f"Changed V11 control file {path}")
    frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip").set_index(KEY)
    if (not frame.index.is_unique or len(frame) != PANELS[panel][0]
            or not np.isfinite(frame[["score_"+m for m in previous.METHODS]]).all().all()):
        raise ValueError(f"Missing or invalid V11 controls for {panel}")
    return frame


def select(train, seed, task, p):
    from research.vote_peer.selector import select_v12

    kw = dict(task=task, seed=seed)
    arms = small.select(*train, task, seed)[0]
    k = len(arms["v4"])
    arms["F"] = f_support(*train, task, k)
    arms["v9"] = select_v9(*train, **kw)[0]
    arms["v10"] = select_v10(*train, **kw)[0]
    arms["v11"], old = select_v11(*train, **kw)
    arms["v12"], info = select_v12(*train, **kw)
    arms["v1"] = select_fast(*train, **kw)[0]
    arms["marginal_own"] = select_marginal(*train, **kw)[0]
    if set(arms) != set(METHODS):
        raise ValueError("Unexpected set of methods")
    for name, cols in arms.items():
        if (not 1 <= len(cols) <= p or cols[0] < 0 or cols[-1] >= p
                or not np.array_equal(cols, np.unique(cols))
                or name not in ("v1", "marginal_own") and len(cols) != (p if name == "full" else k)):
            raise ValueError(f"Invalid support at {seed}, {p}, {task}, {name}")
    return arms, old, info


def measure(panel, key, x, y, kind, score, prior):
    seed, p, task, design, _ = key
    arms, old, info = select((x[:small.N_TRAIN], y[:small.N_TRAIN]), seed, task, p)
    base = arms["v4"]
    k, ref = len(base), prior.loc[key]
    stats = dict(previous.sources(panel, kind, base, arms))
    for field, value in original.movement(kind, base, arms["v12"]).items():
        if field != "contrast_lost" or panel in ("contrast", "mixed"):
            stats[field+"_v12"] = value
    if (k != ref.k or any(old[name] != ref[name] for name in OLD_COUNTS)
            or ref.changed != int(not np.array_equal(arms["v10"], arms["v11"]))
            or any(stats[field] != ref[field] for field in stats if field in ref.index)):
        raise ValueError(f"Source movement or V11 path mismatch at {key}")
    changed = not np.array_equal(arms["v11"], arms["v12"])
    counts = {name: index(info[name]) for name in COUNTS}
    row = dict(zip(KEY, key), k=k, k_v1=len(arms["v1"]), k_marginal_own=len(arms["marginal_own"]),
               changed=int(changed), **counts, **stats)
    if (any(info[n] != old[n] for n in ("probed", "adaptive", "anchors", "screened"))
            or not 0 <= counts["replaced"] <= counts["attempted"] <= counts["adaptive"] <= counts["probed"] <= 1
            or counts["attempted"] != int(counts["adaptive"] and counts["screened"] > 0)
            or changed and not counts["replaced"]
            or not 0 <= counts["blocked"] <= counts["checked"] <= counts["screened"]
            or not 0 <= row["swaps_v12"] == counts["exchanged"] <= counts["budget"] <= min(k, p-k)
            or counts["adaptive"] and counts["checked"]-counts["blocked"] != counts["exchanged"]):
        raise ValueError(f"Inconsistent V12 path at {key}")
    # Only the zero-marginal designs have hidden C (or masked B) sources.
    hidden = ({"challenge": {1, 2, 3, 4}, "contrast": {3, 4}, "mixed": {5, 6}}.get(panel, set())
              if panel != "challenge" or design in ("masked", "copies") else set())
    available = hidden - original.sources(kind[base])
    row["hidden_available"] = len(available)
    for name, cols in arms.items():
        found = len(original.sources(kind[cols]) & available)
        if panel == "mixed" and found != row["hidden_found_"+name]:
            raise ValueError(f"Hidden source mismatch at {key}, {name}")
        row["hidden_found_"+name] = found
    scores = score(x, y, {m: arms[m] for m in ("v11", "v12", "v1", "marginal_own")}, task)
    if abs(scores["score_v11"] - ref.score_v11) > EPS:
        raise ValueError(f"Refitted V11 score differs at {key}")
    row.update({f"score_{name}": ref[f"score_{name}"] for name in previous.METHODS})
    row.update(scores)
    seen = {}
    for name, cols in arms.items():
        value = row["score_"+name]
        same = seen.setdefault(cols.astype(np.int64, copy=False).tobytes(), value)
        if not np.isfinite(value) or abs(value-same) > EPS:
            raise ValueError(f"Invalid score at {key}, {name}")
    return row


def evaluate(panel):
    prior = archive(panel)
    cases = previous.mixed() if panel == "mixed" else original.designs(panel)
    data = pd.DataFrame(measure(panel, *args, prior) for args in cases)
    keys = data.set_index(KEY).index
    if not keys.is_unique or len(keys) != len(prior) or len(prior.index.difference(keys)):
        raise ValueError(f"Incomplete synthetic panel {panel}")
    return data


def summary(lines, panel, data):
    groups = [(previous.LABELS[panel][d], p, copies, small.TASKS[t], g)
              for (d, p, copies, t), g in data.groupby(GROUPS, sort=False)]
    for methods in (TRACK, ("v12", *(m for m in METHODS if m not in TRACK))):
        table(lines, ["设计", "列数", "主信号测量列", "任务", "组数", "K 中位数",
                      *(METHODS[m] for m in methods)], (
            [d, p, copies, t, len(g), f"{g.k.median():g}", *(f"{g['score_'+m].mean():.5f}" for m in methods)]
            for d, p, copies, t, g in groups))
    if panel == "stress":
        lines.extend(["以下两表按设计合并任务与列数。纯噪声组保留重复结构，所有列均与目标无关。", ""])
        subsets = [(previous.LABELS[panel][d], "全部", g) for d, g in data.groupby("design", sort=False)]
    else:
        subsets = [(d, t, g) for d, _, _, t, g in groups]
    table(lines, ["设计", "任务", "尝试", "启用", "检查候选", "排除候选", "列集不同",
                  "对 V11 胜 / 平 / 负", "对 V9 胜 / 平 / 负", "对 V6 胜 / 平 / 负"], (
        [d, t, g.attempted.sum(), g.replaced.sum(), g.checked.sum(), g.blocked.sum(),
         g.changed.sum(), *(wtl(g.score_v12-g["score_"+m]) for m in ("v11", "v9", "unadjusted"))]
        for d, t, g in subsets))
    table(lines, ["设计", "任务", "方法", "换入列", "换入噪声", "换入弱源列", "其中重复",
                  "失去弱源", "新增弱源", "找回隐藏源 / 可找回", "平均保留弱源数"], (
        [d, t, METHODS[m],
         *(g[f"{field}_{m}"].sum() for field in ("swaps", "noise_in", "weak_in", "duplicate_in", "lost", "found")),
         f"{g['hidden_found_'+m].sum()} / {g.hidden_available.sum()}" if g.hidden_available.sum() else "—",
         f"{g['distinct_'+m].mean():.2f}"]
        for d, t, g in subsets for m in TRACK))
    if panel in ("contrast", "mixed"):
        table(lines, ["设计", "任务", "B₁、B₂ 初选 / 总数", *(METHODS[m]+" 移出" for m in TRACK)], (
            [d, t, f"{g.contrast_v4.sum()} / {2*len(g)}", *(g["contrast_lost_"+m].sum() for m in TRACK)]
            for d, t, g in subsets))
    if panel == "mixed":
        lines.extend(["B₃、B₄ 各自保留超过一列时，超出的列计为副本。带噪副本有可能减小测量误差。"
                      "即使输入完全重复，复制列也能改变岭惩罚的实际强度。", ""])
        table(lines, ["设计", "任务", "方法", "B₃、B₄ 副本", "失去 B₃ 或 B₄", "找回 C₁ 或 C₂"], (
            [d, t, METHODS[m], *(g[f"{name}_{m}"].sum() for name in ("copies", "replicated_lost", "hidden_found"))]
            for d, t, g in subsets for m in ("v4", *TRACK)))
    lines.extend([f"[逐组记录]({panel}.csv)", ""])


def describe(frames):
    lines = ["# V12 在已知特征来源上的换列效果", "",
             "共 1,536 组合成配置，沿用 V11 的数据生成器与种子。部分条件共用潜变量、列顺序和测试数据。"
             "这里评估换列机制，不计入 426 组正式对照或计时。", "",
             "每组 768 行训练、768 行测试。选列只使用训练行。基于训练均值和标准差缩放特征，"
             "以 √768 为惩罚系数拟合带截距的岭回归。回归报告 R²，二分类以零为阈值报告平衡准确率。"
             "按种子平均各组得分，胜平负以 V12 减各对照的得分差统计，差值绝对值不超过 10⁻¹² 计平。", "",
             "K 为 V4 的列数。V1 和自主边际自行决定列数，逐组记录各自的 K。其余选列方法与 V4 同宽，"
             "其中同宽边际、同宽 F 和同宽随机直接获得 K。随机每组抽一次。V6 均为未校正版。"
             "核对 V11 四份归档的 SHA-256，重建全部列集，复核归档的特征来源计数与 V11 路径。"
             "重新拟合 V12、V11、V1 和自主边际，核对 V11 得分及相同列集的得分。其余得分来自归档。", "",
             "尝试和启用按配置计，检查与排除按候选列计。列集不同以 V11 为参照。"
             "换列以 V4 初选为参照，包括回退路径。若某弱源在初选中有观测而最终没有，则记为失去该来源。"
             "若初选没有而最终获得，则记为新增。新增的来源中，零边际的来源另计为找回的隐藏源。"
             "换入已有保留观测的同源列，或为同一新来源一次换入多列时的额外列，计作重复换入。"
             "这些统计按组求和。", ""]
    table(lines, ["配置", "组数", "与 V11 列集不同", "对 V11 胜 / 平 / 负",
                  "V12 / V11 失去弱源", "V12 / V11 找回隐藏源", "V12 / V11 重复换入"], (
        [PANELS[panel][1], len(g), g.changed.sum(), wtl(g.score_v12-g.score_v11),
         *(f"{g[q+'_v12'].sum()} / {g[q+'_v11'].sum()}" for q in ("lost", "hidden_found", "duplicate_in"))]
        for panel, g in frames.items()))
    context = {
        "stress": "128 和 512 列各 64 个种子，4,096 列 32 个种子。每个弱源只有一列，重点观察噪声换入与弱源丢失。",
        "challenge": "4,096 列，24 个种子。零边际组观测 Bᵢ − 0.35 A，与连续目标的总体协方差为零。"
                     "重复条件再加 15 个带噪的第一弱源观测。共有四个弱源。",
        "contrast": "种子 879001 至 879024。256 列中有 14 列主信号 A 的带噪观测，两列 A + 0.12 Bᵢ 和两列 Cᵢ − 0.35 A。"
                    "连续目标为 A ± 0.4(B₁ + B₂) + 0.35(C₁ + C₂) 加噪声，同向取正号，反向取负号。"
                    "两个 B 各有一个观测。两个 C 提供隐藏信号。",
        "mixed": "种子 881001 至 881024。320 列中六列为 A 加标准差 0.05 的噪声。"
                 "B₁ 至 B₄ 各有一列 A + 0.13 Bᵢ，其中 B₃ 和 B₄ 各另有三个精确副本或标准差 0.05 的带噪副本。"
                 "两列 Cᵢ − 0.35 A 为隐藏互补信号，其余为噪声。连续目标为 A + 0.4(B₁ − B₂ + B₃ − B₄) "
                 "+ 0.35(C₁ + C₂) 加噪声。",
    }
    for panel, (n, heading) in PANELS.items():
        lines.extend([f"## {heading}（{n:,} 组）", "", context[panel], ""])
        summary(lines, panel, frames[panel])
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
