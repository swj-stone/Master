"""Replay the V14 wide tests and vary the number of hidden sources at fixed signal variance."""
import argparse
from hashlib import sha256
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.conditional_dense.original_tasks.paper_splits import f_support
from research.crossfit_peer.selector import select_v8
from research.crossfit_peer.wide import scores
from research.joint_peer import wide_test as previous
from research.joint_peer.selector import select_v14
from research.joint_peer.wide_test import BACKGROUND, KEY, N_TRAIN, N_TEST, P, TASKS
from research.press_peer.report import EPS, table, wtl
from research.press_peer.selector import select_v13
from research.press_peer.wide_test import SEEDS as INITIAL_SEEDS
from research.selective_peer.selector import select_marginal


SEEDS = range(888001, 888017)
NEW = {"one": 1, "six": 6}
SOURCES = dict(null=0, two=2, exact=3, near=3, **NEW)
DESIGNS = {**previous.DESIGNS, "one": "一个隐藏源加弱代理", "six": "六个隐藏源加弱代理"}
METHODS = {"v15": "V15", "fixed": "固定宽度", "ungated": "关闭筛查", "v8": "V8",
           "v13": "V13", "v14": "V14", "marginal_v15": "同宽边际", "F_v15": "同宽 F",
           "random_v15": "同宽随机", "full": "全特征"}
CONTROLS = ("v8", "v13", "v14")


def challenge():
    """Pair the number of active sources, task and background within each seed."""
    n = N_TRAIN + N_TEST
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 161501])
        a, err = rng.normal(size=(2, n))
        latent = rng.normal(size=(n, 6))
        raw = rng.normal(size=(n, P))
        raw[:, 0] = a
        raw[:, 1:8] += a[:, None]
        raw[:, 14:38] += .15*a[:, None]
        order = rng.permutation(P)
        for bg in BACKGROUND:
            # The first 8, active hidden and weak proxy columns stay dense.
            if bg == "sparse":
                raw[:, 8:14] *= rng.random((n, 6)) < .03
                raw[:, 38:] *= rng.random((n, P-38)) < .03
            for design, count in NEW.items():
                b = .5/np.sqrt(count)
                response = a + b*latent[:, :count].sum(axis=1) + err
                x = raw.copy()
                x[:, 8:8+count] = latent[:, :count] - b*a[:, None]
                x = x[:, order]
                train = x[:N_TRAIN]
                if np.any(train.std(axis=0)==0):
                    raise ValueError("Constant training feature")
                if bg == "sparse":
                    train = sparse.csr_matrix(train)
                for task in TASKS:
                    y = response if task=="regression" else np.where(response>0., 1., -1.)
                    yield seed, bg, design, x, train, y, task, order


def annotate(row, design, order, arms):
    repeated = design in ("exact", "near")
    stop = 14 if repeated else 8+SOURCES[design]
    proxy = ((order>=14) & (order<38)) if design in NEW else np.zeros(P, dtype=bool)
    background = (order>=stop) & ~proxy
    for name, cols in arms.items():
        if (not len(cols) or cols[0]<0 or cols[-1]>=P
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid support for {name}")
        ids = order[cols]
        added = np.setdiff1d(cols, arms["v8"], assume_unique=True)
        deleted = np.setdiff1d(arms["v8"], cols, assume_unique=True)
        row["k_"+name] = len(cols)
        row["signal_"+name] = int(((ids>=8) & (ids<stop)).sum())
        copies = int(((ids>=8) & (ids<12)).sum()) if repeated else 0
        row["excess_"+name] = max(0, copies-1)
        row["sources_"+name] = row["signal_"+name] - row["excess_"+name]
        row["noise_"+name] = int(background[added].sum())
        row["dropped_noise_"+name] = int(background[deleted].sum())
        row["retained_noise_"+name] = int(background[cols].sum())
        row["proxy_"+name] = int(proxy[cols].sum())


def evaluate():
    from research.triage_peer.selector import COUNTERS, select_v15

    for seed, bg, design, x, train, y, task, order in chain(previous.replay(), previous.challenge(), challenge()):
        args, kw = (train, y[:N_TRAIN]), dict(task=task, seed=seed)
        arms = {key: fn(*args, **kw)[0] for key, fn in
                (("v8", select_v8), ("v13", select_v13), ("v14", select_v14))}
        row = dict(seed=seed, background=bg, design=design, task=task, available=SOURCES[design])
        for name, opts in (("v15", {}), ("fixed", {"fixed": True}), ("ungated", {"gate": False})):
            cols, info = select_v15(*args, **kw, **opts)
            arms[name] = cols
            if (len(arms["v8"])-len(cols)!=info["deleted"] or info["deleted"]<0
                    or len(np.setdiff1d(cols, arms["v8"]))!=info["accepted"]):
                raise ValueError(f"Invalid exchange accounting for {name} at {seed}")
            row.update({f if name=="v15" else f+"_"+name: info[f] for f in COUNTERS})
        if any(len(arms[name])!=len(arms["v8"]) for name in ("v13","v14","fixed")):
            raise ValueError(f"Fixed-width mismatch at {seed}")
        k = row["k"] = len(arms["v15"])
        arms["marginal_v15"] = select_marginal(*args, width=k, **kw)[0]
        # The generator retains an exact dense copy, including the zeros of the CSR background.
        arms["F_v15"] = f_support(x[:N_TRAIN], y[:N_TRAIN], task, k)
        arms["random_v15"] = np.sort(np.random.default_rng(seed).permutation(P)[:k])
        arms["full"] = np.arange(P)
        if any(len(cols)!=k for name, cols in arms.items() if name.endswith("_v15")):
            raise ValueError(f"Incorrect supplied width at {seed}")
        annotate(row, design, order, arms)
        yield {**row, **scores(x, y, arms, task)}


def verify(data):
    expected = set(chain(product(INITIAL_SEEDS, BACKGROUND, ("null", "two"), TASKS),
                         product(previous.SEEDS, BACKGROUND, ("exact", "near"), TASKS),
                         product(SEEDS, BACKGROUND, NEW, TASKS)))
    if len(data)!=len(expected) or set(data[KEY].itertuples(index=False, name=None))!=expected:
        raise ValueError("Invalid wide test keys")
    path = Path(previous.__file__).parent/"evidence/wide_test.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()!=(
            "e1164ccc8d5267e09782fd0b83be714c5c641d16d315cdbbe881d99003ceba38"):
        raise ValueError("Changed V14 wide controls")
    old = pd.read_csv(path, keep_default_na=False, float_precision="round_trip").set_index(KEY)
    replay = data.set_index(KEY).loc[old.index]
    if len(replay)!=256 or not replay.k_v8.equals(old.k):
        raise ValueError("Different V8 widths")
    for name in CONTROLS:
        for field in ("score", "signal", "excess", "sources", "noise"):
            key = field+"_"+name
            if not np.allclose(replay[key], old[key], rtol=0., atol=EPS):
                raise ValueError(f"Changed V14 archive control {key}")


def describe(data):
    lines = ["# V15 隐藏信号与弱代理试验", "",
             "前 256 组复用 [V14 高维试验](../../joint_peer/evidence/wide_test.md)，重新计算 V8、V13、V14 并核对列数、来源和得分。"
             "新增 128 组由 16 个新种子（888001 至 888016）、密集和稀疏背景、二分类和回归、1 个和 6 个隐藏源交叉生成。"
             "种子内各条件共享随机变量。每组 4,096 列，独立生成的样本中前 768 行训练，后 768 行测试。", "",
             "新增设计取相互独立的标准正态 A、C₁ 至 C₆ 和各噪声。设 h 为隐藏源数，b = 0.5/√h，"
             "目标为 A + b(C₁ + … + Cₕ) 加单位噪声。隐藏部分总方差固定为 0.25，观测 Cᵢ − bA 与连续目标总体协方差为零。"
             "保留 A 和七列带噪声的 A。另有 24 列 0.15A 加独立单位噪声，边际上与目标相关，在给定 A 后不提供额外信息。"
             "纯背景列为独立标准正态噪声，稀疏背景中每个元素以 97% 概率置零，选列用 CSR。列序随机打乱。", "",
             "所有方法使用同一训练集。标准化参数从训练行估计，最终岭模型带截距，斜率惩罚固定为 √768。"
             "回归取 R²，分类按目标正负划分，预测阈值为零，取平衡准确率。"
             "固定宽度关闭缩列，关闭筛查停用投影前筛查。三种同宽对照直接取得 V15 的列数。"
             "F 用完整训练行的单变量 F 统计量，对稀疏背景使用其保留零值的稠密矩阵，随机法每组按种子抽一次。"
             "本试验不计时。胜平负均为 V15 相对对照，绝对差不超过 10⁻¹² 计平。", ""]
    table(lines, ["条件", "背景", "指标", "组数", "平均 V8 宽度", "平均 V15 宽度", *METHODS.values()], (
        [DESIGNS[d], bg, "R²" if task=="regression" else "平衡准确率", len(g),
         f"{g.k_v8.mean():.2f}", f"{g.k.mean():.2f}", *(f"{g['score_'+m].mean():.5f}" for m in METHODS)]
        for (d,bg,task),g in data.groupby(["design","background","task"], sort=False)))
    lines.extend(["## 分条件比较", ""])
    groups = data.groupby("design", sort=False)
    table(lines, ["条件", "组数", "缩列组数", "筛查拦下组数", "启动扩展组数",
                  *(label+" 胜 / 平 / 负" for m,label in METHODS.items() if m!="v15")], (
        [DESIGNS[d], len(g), g.deleted.gt(0).sum(),g.screened.sum(),g.expanded.sum(),
         *(wtl(g.score_v15-g["score_"+m]) for m in METHODS if m!="v15")]
        for d,g in groups))
    lines.extend(["## 选中与移出的列", "",
                  "按配置求和，隐藏源至少有一列入选即计一次。额外副本仅在完全或近似重复设计中出现。"
                  "弱代理只指新增设计中的 24 列。纯背景列的换入与移出以 V8 为参照，保留数包含 V8 已选中的部分。", ""])
    table(lines, ["条件", "方法", "隐藏源覆盖", "额外副本", "弱代理", "纯背景保留", "纯背景换入", "纯背景移出"], (
        [DESIGNS[d], label, f"{g['sources_'+m].sum()} / {g.available.sum()}" if g.available.sum() else "—",
         *(g[k+"_"+m].sum() for k in ("excess","proxy","retained_noise","noise","dropped_noise"))]
        for d,g in groups for m,label in METHODS.items()))
    lines.extend(["[逐组明细](wide_test.csv)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    verify(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder/"wide_test.csv", index=False)
    (folder/"wide_test.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} wide cases, including {len(SEEDS)*8} new configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
