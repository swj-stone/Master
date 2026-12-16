"""Replay V13's 4,096-column panel and test jointly selected redundant signals."""
import argparse
from hashlib import sha256
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.crossfit_peer.mechanism import N_TEST, N_TRAIN
from research.crossfit_peer.selector import select_v8
from research.crossfit_peer.wide import scores
from research.fused_peer.selector import select_v4
from research.press_peer import wide_test as previous
from research.press_peer.report import EPS, table, wtl
from research.press_peer.selector import select_v13
from research.vote_peer.selector import select_v12


SEEDS = range(887001, 887017)
P = previous.P
BACKGROUND = ("dense", "sparse")
TASKS = ("regression", "classification")
DESIGNS = {"null": "无隐藏源", "two": "两个隐藏源", "exact": "完全重复", "near": "近似重复"}
METHODS = {"v14": "V14", "independent": "逐对", "v13": "V13", "v12": "V12", "v8": "V8"}
KEY = ["seed", "background", "design", "task"]


def replay():
    for seed, bg, b, *case in previous.cases():
        yield seed, bg, "two" if b else "null", *case


def challenge():
    """Four copies of one masked source compete with two independent masked sources."""
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 80127])
        n = N_TRAIN + N_TEST
        a, c, d, e, noise = rng.normal(size=(5, n))
        y = a + .4 * (c + d + e) + noise
        x = rng.normal(size=(n, P))
        x[:, 0] = a
        x[:, 1:8] += a[:, None]
        x[:, 8] = c - .4*a
        x[:, 12] = d - .4*a
        x[:, 13] = e - .4*a
        jitter = x[:, 9:12].copy()
        order = rng.permutation(P)
        for bg in BACKGROUND:
            if bg == "sparse":
                x[:, 14:] *= rng.random(size=(n, P-14)) < .03
            for design, sigma in (("exact", 0.), ("near", .05)):
                x[:, 9:12] = x[:, 8:9] + sigma*jitter
                z = x[:, order]
                train = z[:N_TRAIN]
                if np.any(train.std(axis=0) == 0):
                    raise ValueError("Constant training feature")
                if bg == "sparse":
                    train = sparse.csr_matrix(train)
                for task in TASKS:
                    target = y if task == "regression" else np.where(y > 0, 1., -1.)
                    yield seed, bg, design, z, train, target, task, order


def evaluate():
    from research.joint_peer.selector import select_v14

    for seed, bg, design, x, train, y, task, order in chain(replay(), challenge()):
        args, kw = (train, y[:N_TRAIN]), dict(task=task, seed=seed)
        arms = {name: f(*args, **kw)[0] for name, f in
                (("v4", select_v4), ("v8", select_v8), ("v12", select_v12), ("v13", select_v13))}
        joint_trace, single_trace = {}, {}
        arms["v14"], info = select_v14(*args, trace=joint_trace, **kw)
        arms["independent"], single = select_v14(*args, joint=False, trace=single_trace, **kw)
        exhaustive, plain = select_v14(*args, prune=False, **kw)
        if (not np.array_equal(exhaustive, arms["v14"]) or plain["pruned"]
                or info["proposed"] != plain["proposed"]):
            raise ValueError(f"Pruning changed support at {seed}, {bg}, {design}, {task}")
        if (info["proposed"] != single["proposed"]
                or any(not np.array_equal(joint_trace.get(key), single_trace.get(key))
                       for key in ("base", "removed", "incoming", "validation", "matrix"))):
            raise ValueError("The joint and independent rules need the same proposed pairs")
        k = len(arms["v4"])
        row = dict(seed=seed, background=bg, design=design, task=task, k=k,
                   expanded=info["expanded"], pruned=info["pruned"], proposed=info["proposed"],
                   proposed_independent=single["proposed"], accepted=info["accepted"],
                   accepted_independent=single["accepted"])
        repeated = design in ("exact", "near")
        stop = 14 if repeated else (10 if design == "two" else 8)
        proposed = order[joint_trace.get("incoming", np.array([], dtype=int))]
        if len(proposed) != info["proposed"]:
            raise ValueError("Missing proposal trace")
        row["proposed_c"] = int(((proposed >= 8) & (proposed < 12)).sum()) if repeated else 0
        row["proposed_other"] = int(((proposed >= (12 if repeated else 8)) & (proposed < stop)).sum())
        for name, cols in arms.items():
            if (len(cols) != k or not np.array_equal(cols, np.unique(cols))
                    or cols[0] < 0 or cols[-1] >= P):
                raise ValueError(f"Invalid {name} support")
            new = np.setdiff1d(cols, arms["v8"], assume_unique=True)
            if name in ("v14", "independent"):
                n_added = info["accepted"] if name == "v14" else single["accepted"]
                if n_added != len(new):
                    raise ValueError(f"Inconsistent exchange count for {name}")
            ids = order[cols]
            hidden = int(((ids >= 8) & (ids < stop)).sum())
            copies = int(((ids >= 8) & (ids < 12)).sum()) if repeated else 0
            row["signal_"+name] = hidden
            row["excess_"+name] = max(0, copies - 1)
            row["sources_"+name] = hidden - row["excess_"+name]
            row["noise_"+name] = int((order[new] >= stop).sum())
        yield {**row, **scores(x, y, arms, task)}


def verify(data):
    expected = set(chain(product(previous.SEEDS, BACKGROUND, ("null", "two"), TASKS),
                         product(SEEDS, BACKGROUND, ("exact", "near"), TASKS)))
    if len(data) != len(expected) or set(data[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing or duplicated synthetic configurations")
    path = Path(previous.__file__).parent / "evidence/wide_test.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != (
            "3bdfd5b9416f1b81ca6e77e1089ef8aef98afd336b1ebc73ea1aa1ad7429d211"):
        raise ValueError("Changed V13 wide-test archive")
    old = pd.read_csv(path, float_precision="round_trip")
    old["design"] = np.where(old.effect.gt(0), "two", "null")
    old = old.set_index(KEY)
    part = data.set_index(KEY).loc[old.index]
    for col in ["k", *(f"{f}_{a}" for a in ("v4", "v8", "v12", "v13") for f in ("score", "signal"))]:
        if not np.allclose(part[col], old[col], rtol=0., atol=EPS):
            raise ValueError(f"Changed synthetic control for {col}")


def describe(data):
    lines = ["# 隐藏信号与重复测量", "",
             "复测 V13 的 128 组配置，核对列数、隐藏列数和四种历史方法的测试得分。"
             "原设计的连续目标为 A + b(C + D) 加单位噪声，另观测 C − bA、D − bA，b 为 0 或 0.4。"
             "新增 128 组用种子 887001 至 887016，"
             "每个种子配对密集和稀疏背景、完全和近似重复、回归和二分类。"
             "每组有 4,096 列，训练和测试各 768 行。各设计内共享随机样本，配置并非独立数据集。", "",
             "新增设计的连续目标为 A + 0.4(C + D + E) 加单位噪声。A、C、D、E 和所有噪声相互独立且服从标准正态分布。"
             "保留 A 和七列带单位噪声的 A。隐藏列为 C − 0.4A、D − 0.4A 和 E − 0.4A，均与连续目标总体协方差为零。"
             "再加入第一列隐藏信号的三份副本，完全重复时原样复制，近似重复时各加标准差 0.05 的独立正态噪声。"
             "其余列为无关噪声，稀疏背景中每个无关元素有 97% 概率置零，按 CSR 选列。所有列随机打乱。", "",
             "选列和标准化仅用训练行。最终模型为带截距岭回归，惩罚系数 √768。回归报告平均 R²，"
             "分类按连续目标符号划分，预测阈值为零，报告平均平衡准确率。逐对版本仅关闭联合判断。"
             "各方法逐组同宽。关闭剪枝后核对 V14 列集一致。此项不计时，差值绝对值不超过 10⁻¹² 计平。", ""]
    groups = data.groupby(["design", "background", "task"], sort=False)
    table(lines, ["设计", "背景", "任务", "组数", *METHODS.values(),
                  "V14 对逐对胜 / 平 / 负", "V14 对 V13 胜 / 平 / 负", "V14 对 V8 胜 / 平 / 负"], (
        [DESIGNS[design], bg, task, len(g), *(f"{g['score_'+a].mean():.5f}" for a in METHODS),
         *(wtl(g.score_v14-g["score_"+a]) for a in ("independent", "v13", "v8"))]
        for (design, bg, task), g in groups))
    lines.extend(["## 最终列集覆盖哪些信号", "",
                  "每个隐藏源至少入选一列即计一次。重复列数为同一隐藏源超过一列的部分，"
                  "新增噪声按相对 V8 换入的无关列计。下表按配置求和，核对重复列减少时隐藏源覆盖是否下降。"
                  "重复列会改变岭惩罚的有效大小，重复次数减少未必提高预测得分。", ""])
    table(lines, ["设计", "方法", "配置", "隐藏源覆盖 / 可覆盖", "额外重复列", "新增噪声"], (
        [DESIGNS[design], label, len(g),
         f"{g['sources_'+a].sum()} / {len(g)*dict(null=0, two=2, exact=3, near=3)[design]}",
         g["excess_"+a].sum(), g["noise_"+a].sum()]
        for design, g in data.groupby("design", sort=False) for a, label in METHODS.items()))
    lines.extend(["## 联合判断与逐对判断", "",
                  "两种规则使用相同提案和局部得分矩阵。多个 C 提案指至少两列来自同一隐藏源 C 的配置数。"
                  "提案和接受数按列对累计，后三列计配置数。", ""])
    table(lines, ["设计", "多个 C 提案", "提案", "联合接受", "逐对接受", "重复列减少 / 相同 / 增加",
                  "源覆盖增加 / 相同 / 减少", "测试胜 / 平 / 负"], (
        [DESIGNS[design], g.proposed_c.ge(2).sum(), g.proposed.sum(), g.accepted.sum(), g.accepted_independent.sum(),
         wtl(g.excess_independent-g.excess_v14), wtl(g.sources_v14-g.sources_independent),
         wtl(g.score_v14-g.score_independent)] for design, g in data.groupby("design", sort=False)))
    lines.extend(["[逐组记录](wide_test.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    verify(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "wide_test.csv", index=False)
    (folder / "wide_test.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} wide tests, including {len(SEEDS)*8} new configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
