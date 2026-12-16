"""Check duplicate selections, source loss and test scores outside the V10 timer."""
import argparse
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.conditional_dense.original_tasks.paper_splits import f_support
from research.consensus_peer import challenge, stress
from research.consensus_peer.selector import select_v9
from research.crossfit_peer import mechanism as small, wide
from research.peer_validation.report import EPS
from research.residual_peer.stability import wtl
from research.selective_peer.report import table


ARCHIVE = Path(stress.__file__).parent / "evidence"
CHECKSUMS = {
    "stress": "9c81a4456f78df4abc63ee4e978801263e1564d35d39cf9c6f859080d2b1ca15",
    "challenge": "a3b331f81e198f3ceeb4b66bee3cd72c38ab6353186adbb061e5d30bd9a707d1",
}
SEEDS = range(879001, 879025)
SIGNS = {"aligned": 1, "opposing": -1}
LABELS = {"aligned": "同向", "opposing": "反向"}
METHODS = {"v10": "V10", **challenge.METHODS}
TRACK = ("v10", "v9", "v7", "unadjusted")
COUNTS = ("probed", "adaptive", "anchors", "budget", "exchanged", "updates", "screened")


def archive(panel):
    path = ARCHIVE / f"{panel}.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CHECKSUMS[panel]:
        raise ValueError(f"Modified V9 control file {path}")
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    if panel == "challenge":
        data = data.assign(p=wide.P, copies=16)
    prior = data.set_index(stress.KEY)
    if not prior.index.is_unique or not np.isfinite(prior.filter(like="score_")).all().all():
        raise ValueError(f"Invalid V9 controls for {panel}")
    return prior


def contrast(seed):
    """Two measurements have unique weak components despite correlation above .98 in population."""
    rng = np.random.default_rng([seed, 7913])
    n, p = small.N_TRAIN + small.N_TEST, 256
    a, b, c, error = rng.normal(size=(n, 1)), rng.normal(size=(n, 2)), rng.normal(size=(n, 2)), rng.normal(size=n)
    x = rng.normal(size=(n, p))
    x[:, :14] = a + .06*x[:, :14]
    x[:, 14:16] = a + .12*b
    x[:, 16:18] = c - .35*a
    kind = np.zeros(p, dtype=int)
    kind[:14] = -1
    kind[14:18] = [1, 2, 3, 4]
    order = rng.permutation(p)
    x, kind = x[:, order], kind[order]
    for design, sign in SIGNS.items():
        y = a[:, 0] + sign*.4*b.sum(axis=1) + .35*c.sum(axis=1) + error
        for task in small.TASKS:
            target = np.where(y > 0., 1., -1.) if task == "classification" else y
            yield design, task, x, target, kind


def designs(panel):
    # Common source labels: -1 strong proxy, 0 irrelevant, positive distinct weak source ID.
    if panel == "stress":
        for key, x, y, original, scorer in stress.designs():
            kind = np.where(original == 1, -1, 0)
            kind[original == 2] = np.arange(1, 1 + (original == 2).sum())
            yield key, x, y, kind, scorer
    else:
        seeds, generator, scorer = ((challenge.SEEDS, challenge.designs, wide.scores)
                                    if panel == "challenge" else (SEEDS, contrast, small.scores))
        for seed in seeds:
            for design, task, x, y, kind in generator(seed):
                yield (seed, x.shape[1], task, design, 16), x, y, kind, scorer


def sources(labels):
    return set(labels[labels > 0])


def movement(kind, base, chosen):
    """Count duplicate incoming weak measurements after accounting for simultaneous drops."""
    added = kind[np.setdiff1d(chosen, base, assume_unique=True)]
    removed = kind[np.setdiff1d(base, chosen, assume_unique=True)]
    kept = kind[np.intersect1d(chosen, base, assume_unique=True)]
    before, after = sources(kind[base]), sources(kind[chosen])
    weak = int((added > 0).sum())
    duplicates = weak - len(sources(added) - sources(kept))
    if len(added) != len(removed) or not 0 <= duplicates <= weak:
        raise ValueError("Inconsistent source accounting")
    return dict(swaps=len(added), weak_in=weak, duplicate_in=duplicates, noise_in=int((added == 0).sum()),
                weak_out=int((removed > 0).sum()), lost=len(before - after), found=len(after - before),
                contrast_lost=len((before - after) & {1, 2}))


def measure(panel, key, x, y, kind, scorer, prior):
    from research.guarded_peer.selector import select_v10

    seed, p, task, _, _ = key
    train = x[:small.N_TRAIN], y[:small.N_TRAIN]
    arms = small.select(*train, task, seed)[0]
    base = arms["v4"]
    k = len(base)
    arms["F"] = f_support(*train, task, k)
    arms["v9"], old = select_v9(*train, task=task, seed=seed)
    arms["v10"], info = select_v10(*train, task=task, seed=seed)
    counts = {name: index(info[name]) for name in COUNTS}
    row = dict(zip(stress.KEY, key), k=k, **counts)
    for method, cols in arms.items():
        if (len(cols) != (p if method == "full" else k) or cols[0] < 0 or cols[-1] >= p
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid support for {method} at {key}")
        selected = kind[cols]
        row["weak_"+method] = int((selected > 0).sum())
        row["distinct_"+method] = len(sources(selected))
        row["null_"+method] = int((selected == 0).sum())
        if panel == "contrast":
            row["contrast_"+method] = len(sources(selected) & {1, 2})
        if method in TRACK:
            for field, value in movement(kind, base, cols).items():
                if field != "contrast_lost" or panel == "contrast":
                    row[f"{field}_{method}"] = value
    if (not 0 <= row["swaps_v10"] == counts["exchanged"] <= counts["budget"] <= min(k, p-k)
            or row["swaps_v9"] != old["exchanged"]
            or not 0 <= counts["adaptive"] <= counts["probed"] <= 1 or not 0 <= counts["updates"] <= 8
            or not 3*counts["adaptive"] <= counts["anchors"] <= min(8, k)
            or (counts["adaptive"] and (counts["budget"] > min(k//2, 8)
                                        or counts["screened"] < counts["exchanged"]))
            or (not counts["adaptive"] and not np.array_equal(arms["v10"], arms["unadjusted"]))):
        raise ValueError(f"Inconsistent exchange counts at {key}")

    # Refit V9 to verify the generated inputs, plus V10 and any missing control (F in stress).
    if prior is None:
        row.update(scorer(x, y, arms, task))
    else:
        ref = prior.loc[key]
        if (k != ref.k or old["adaptive"] != ref.adaptive or old["exchanged"] != ref.exchanged
                or any(row[name] != ref[name] for name in row
                       if name in ref and name.startswith(("weak_", "distinct_", "null_")))):
            raise ValueError(f"Archived width or source counts differ at {key}")
        rerun = {m: cols for m, cols in arms.items() if m == "v9" or "score_"+m not in ref}
        measured = scorer(x, y, rerun, task)
        if abs(measured["score_v9"] - ref.score_v9) > EPS:
            raise ValueError(f"Cannot reproduce archived V9 score at {key}")
        row.update({f"score_{m}": ref[f"score_{m}"] for m in arms if m not in rerun})
        row.update(measured)
    seen = {}
    for m, cols in arms.items():
        score = row["score_"+m]
        previous = seen.setdefault(cols.astype(np.int64, copy=False).tobytes(), score)
        if not np.isfinite(score) or abs(previous-score) > EPS:
            raise ValueError(f"Invalid or inconsistent test score at {key}")
    return row


def evaluate(panel):
    reference = archive(panel) if panel in CHECKSUMS else None
    rows = [measure(panel, *args, reference) for args in designs(panel)]
    data = pd.DataFrame(rows)
    keys = data.set_index(stress.KEY).index
    expected = (reference.index if reference is not None else
                pd.MultiIndex.from_product([SEEDS, [256], list(small.TASKS), list(SIGNS), [16]]))
    if not keys.is_unique or len(keys) != len(expected) or len(expected.difference(keys)):
        raise ValueError(f"Incomplete replay for {panel}")
    return data


def summary(lines, panel, data):
    labels = dict(stress=small.DESIGNS, challenge=challenge.DESIGNS, contrast=LABELS)[panel]
    groups = [(labels[d], p, copies, small.TASKS[t], g)
              for (d, p, copies, t), g in data.groupby(stress.GROUPS, sort=False)]
    headings = ["设计", "列数", "主信号测量列", "任务"]
    table(lines, [*headings, "组数", "K 中位数", *METHODS.values(), "对 V9", "对 V7", "对 V6"], (
        [d, p, copies, task, len(g), f"{g.k.median():g}",
         *(f"{g['score_'+m].mean():.5f}" for m in METHODS),
         *(wtl(g.score_v10 - g["score_"+m]) for m in TRACK[1:])]
        for d, p, copies, task, g in groups))
    if panel == "stress":
        lines.extend(["换列构成在下表按相同设计合并列数和任务。纯噪声组保留了重复测量结构，"
                      "但列与响应无关，全部计为噪声。各列数和任务的明细见 CSV。", ""])
        subsets = [(labels[d], "全部", g) for d, g in data.groupby("design", sort=False)]
    else:
        subsets = [(d, task, g) for d, _, _, task, g in groups]
    table(lines, ["设计", "任务", "方法", "组数", "换入总列", "换入噪声", "换入弱源列", "其中重复",
                  "失去弱源", "新增弱源", "平均保留弱源数"], (
        [design, task, METHODS[m], len(g),
         *(g[f"{name}_{m}"].sum() for name in ("swaps", "noise_in", "weak_in", "duplicate_in", "lost", "found")),
         f"{g['distinct_'+m].mean():.2f}"]
        for design, task, g in subsets for m in TRACK))
    if panel == "contrast":
        lines.extend(["两列 A + 0.12 B 是高相关且含有独特信号的列。下表按各配置累加，"
                      "仅计 V4 初选内这两列被移出的次数。V4 命中次数是计算各方法误删比例时的分母。", ""])
        table(lines, ["方向", "任务", "V4 命中 / 可选", *(METHODS[m]+" 移出" for m in TRACK)], (
            [d, task, f"{g.contrast_v4.sum()} / {2*len(g)}",
             *(g[f"contrast_lost_{m}"].sum() for m in TRACK)] for d, task, g in subsets))
    lines.extend([f"[逐组记录]({panel}.csv)", ""])


def describe(frames):
    lines = ["# V10 的重复换入与误删检验", "",
             "每组 768 行训练、768 行测试。先在训练数据上确定列集，再用训练均值和标准差缩放，"
             "拟合带截距的岭回归，惩罚系数为 √768。回归报告 R²，二分类以零为阈值报告平衡准确率。"
             "每一行按种子平均得分，末三列是 V10 的胜 / 平 / 负，得分绝对差不超过 10⁻¹² 计平。"
             "各选列方法的列数逐组与 V4 核对，同宽边际、F 和随机直接得到 K。V6 指未校正版。"
             "同一种子下的条件和任务可能共享样本。这些合成配置均不计入正式 426 组及其耗时。", "",
             "换列以 V4 初选为基准，含回退路径。计数先按配置计算，再逐项累加。"
             "弱源按生成时的潜变量编号识别。换入某个仍有观测留在列集中的弱源，或一次换入同一新弱源的多列时，"
             "已有来源的新增列计为重复。失去弱源表示原本选中的某个弱源最终一列都没留下。"
             "新增弱源要求初选时未选中该来源。主信号的普通测量列单独计数，不计弱源和噪声。", "",
             "复验组校验 V9 归档文件 SHA-256，重建数据与各方法列集，核对归档中的 K、弱源列数和 V9 换列数。"
             "复算 V9 与 V10 的测试得分，旧归档缺少的 F 对照另行计算，其余对照复用归档得分。"
             "新生成的第三组全部重新选列和拟合。", "",
             "## 重放 1,152 组强源、弱源与噪声配置", "",
             "沿用 V8 的生成器。128 和 512 列各用 64 个种子，4,096 列用 32 个种子。"
             "有弱源时每个弱源只有一列，因此本组主要观察噪声换入和弱源丢失。纯噪声组的测量列数仅标记设计。", ""]
    summary(lines, "stress", frames["stress"])
    lines.extend(["## 重放 192 组隐藏互补信号配置", "",
                  "沿用 V9 的 24 个种子。主信号 A 有 16 个测量列。普通弱源直接观测四个 B。"
                  "零边际组观测 B − 0.35 A，使其与连续响应的总体协方差为零。"
                  "重复条件另加 15 列带噪声的第一弱源观测。", ""])
    summary(lines, "challenge", frames["challenge"])
    lines.extend(["## 新增 96 组近似重复列中的独特信号", "",
                  "种子 879001 至 879024。各潜变量和噪声独立服从标准正态分布。"
                  "256 列中，14 列为 A 加标准差为 0.06 的噪声，另两列分别为 A + 0.12 B₁ 与 A + 0.12 B₂，"
                  "两列总体相关系数约为 0.986。另有两列 Cᵢ − 0.35 A，其余为噪声。"
                  "连续响应为 A ± 0.4(B₁ + B₂) + 0.35(C₁ + C₂) 加标准正态噪声。"
                  "同向组取正号，反向组取负号，二分类以连续响应的符号为类别。"
                  "两个 B 和两个 C 共计四个弱源，只有 A + 0.12 B 两列能提供 B 的信息。", ""])
    summary(lines, "contrast", frames["contrast"])
    return "\n".join(lines)


def run(folder):
    frames = {}
    with threadpool_limits(1):
        for panel, n in (("stress", 1152), ("challenge", 192), ("contrast", 96)):
            frames[panel] = evaluate(panel)
            if len(frames[panel]) != n:
                raise ValueError(f"Unexpected number of cases in {panel}")
            print(f"Verified {panel}: {n} configurations", flush=True)
    report = describe(frames)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in frames.items():
        data.to_csv(folder / (name + ".csv"), index=False)
    (folder / "stress.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
