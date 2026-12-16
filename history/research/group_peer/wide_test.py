"""Replay V15 wide tasks and contrast useful and redundant weak feature groups."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.joint_peer import wide_test as original
from research.triage_peer import wide_test as previous
from research.triage_peer.selector import COUNTERS as OLD_COUNTERS, select_v15
from research.triage_peer.wide_test import (
    BACKGROUND, EPS, KEY, N_TEST, N_TRAIN, TASKS, f_support, scores, select_marginal, select_v8,
    table, wtl,
)


DIGEST = "fe939a9ae4b586e99b2325692bcd58f24520806c825b7497f59292279fbca8c5"
SEEDS = range(889001, 889017)
LARGE_SEEDS = range(889101, 889117)
LARGE_N = 6144
NEW = {"weak": "独立弱信号", "proxy": "冗余弱代理"}
DESIGNS = {**previous.DESIGNS, **NEW}
METHODS = {"v16": "V16", "v15": "V15", "restore": "全部恢复", "v8": "V8",
           "marginal_v16": "同宽边际", "F_v16": "同宽 F", "random_v16": "同宽随机", "full": "全特征"}


def paired_groups(n_train=N_TRAIN, seeds=SEEDS):
    """Match every weak column's marginal covariance but vary its value given the core."""
    n, p = n_train+N_TEST, 256
    for seed in seeds:
        rng = np.random.default_rng([seed, 161602])
        x = rng.normal(size=(n, p))
        a = x[:, :8].sum(axis=1)/np.sqrt(8)
        b = 1./np.sqrt(64)
        y = a + b*x[:, 8:72].sum(axis=1) + rng.normal(size=n)
        proxies = b*a[:, None] + np.sqrt(1.-b*b)*rng.normal(size=(n, 64))
        order = rng.permutation(p)
        for bg in BACKGROUND:
            if bg == "sparse":
                x[:, 72:] *= rng.random((n, p-72)) < .03
            for design in NEW:
                z = x[:, order]
                if design == "proxy":
                    mask = (order >= 8) & (order < 72)
                    z[:, mask] = proxies[:, order[mask]-8]
                train = z[:n_train]
                if np.any(train.std(axis=0) == 0.):
                    raise ValueError("Constant training column")
                if bg == "sparse":
                    train = sparse.csr_matrix(train)
                for task in TASKS:
                    target = y if task == "regression" else np.where(y > 0., 1., -1.)
                    yield seed, bg, design, z, train, target, task, order


def restore(before, trace, deleted):
    """Undo pure deletions only. A new fixed-width search could change the swap mask."""
    if not deleted:
        return before
    old = trace.get("removed", np.empty(0, dtype=int))
    swapped = old[(trace["mask"] & (1 << np.arange(len(old)))) != 0]
    return np.union1d(before, np.setdiff1d(trace["base"], swapped))


def annotate(row, order, arms):
    design = row["design"]
    if design not in NEW:
        previous.annotate(row, design, order, arms)
        row["available"] = previous.SOURCES[design]
    else:
        row["available"] = 64 if design == "weak" else 0
        for name, cols in arms.items():
            ids = order[cols]
            group = int(((ids >= 8) & (ids < 72)).sum())
            row["k_"+name] = len(cols)
            row["signal_"+name] = row["sources_"+name] = group if design == "weak" else 0
            row["proxy_"+name] = group if design == "proxy" else 0
            row["excess_"+name] = 0
            row["retained_noise_"+name] = int((ids >= 72).sum())
    for name, cols in arms.items():
        row["core_"+name] = int((order[cols] < 8).sum())
        if sum(row[f+"_"+name] for f in ("core","signal","proxy","retained_noise")) != len(cols):
            raise ValueError(f"Incorrect feature attribution in {design}, {name}")
    for field in ("core", "sources", "excess", "proxy", "retained_noise"):
        row["restored_"+field] = row[field+"_v16"]-row[field+"_v15"]
        row["offered_"+field] = row[field+"_restore"]-row[field+"_v15"]


def large_scores(x, y, arms, task):
    """Use the smaller primal ridge system on the tall, 256-column panel."""
    z = x-x[:LARGE_N].mean(axis=0)
    z /= x[:LARGE_N].std(axis=0)
    train, test = z[:LARGE_N], z[LARGE_N:]
    mean = y[:LARGE_N].mean()
    truth = y[LARGE_N:]
    gram = train.T @ train
    gram.flat[::len(gram)+1] += np.sqrt(LARGE_N)
    target = train.T @ (y[:LARGE_N]-mean)
    result = {}
    for method, cols in arms.items():
        coef = np.linalg.solve(gram[np.ix_(cols, cols)], target[cols])
        pred = test[:, cols] @ coef + mean
        if task == "classification":
            score = .5*((pred[truth>0]>0).mean() + (pred[truth<0]<=0).mean())
        else:
            score = 1.-np.sum((truth-pred)**2)/np.sum((truth-truth.mean())**2)
        if not np.isfinite(score):
            raise ValueError(f"Invalid score for {method}")
        result["score_"+method] = score
    return result


def evaluate():
    from research.group_peer.selector import COUNTERS, select_v16

    cases = chain(original.replay(), original.challenge(), previous.challenge(), paired_groups(),
                  paired_groups(LARGE_N, LARGE_SEEDS))
    for i, (seed, bg, design, x, train, y, task, order) in enumerate(cases, 1):
        n = train.shape[0]
        args, kw = (train, y[:n]), dict(seed=seed, task=task)
        arms, trace = {}, {}
        arms["v8"] = select_v8(*args, **kw)[0]
        arms["v15"], old = select_v15(*args, trace=trace, **kw)
        arms["restore"] = restore(arms["v15"], trace, old["deleted"])
        arms["v16"], info = select_v16(*args, **kw)
        k, p = len(arms["v16"]), len(order)
        if (len(arms["restore"]) != len(arms["v8"]) or len(arms["restore"])-k != info["deleted"]
                or info["offered"] != old["deleted"]
                or any(old[c] != info[c] for c in OLD_COUNTERS if c != "deleted")
                or not np.isin(arms["v15"], arms["v16"]).all()
                or not np.isin(arms["v16"], arms["restore"]).all()
                or len(np.setdiff1d(arms["v16"], arms["v8"])) != info["accepted"]):
            raise ValueError(f"Invalid group modification at {seed}, {bg}, {design}, {task}")
        arms["marginal_v16"] = select_marginal(*args, width=k, **kw)[0]
        arms["F_v16"] = f_support(x[:n], y[:n], task, k)
        arms["random_v16"] = np.sort(np.random.default_rng(seed).permutation(p)[:k])
        arms["full"] = np.arange(p)
        for name, cols in arms.items():
            if (not len(cols) or cols[0] < 0 or cols[-1] >= p
                    or not np.array_equal(cols, np.unique(cols)) or (name.endswith("_v16") and len(cols) != k)):
                raise ValueError(f"Invalid support at {seed}, {name}")
        row = dict(seed=seed, background=bg, design=design, task=task, p=p, k=k, n_train=n,
                   restored=k-len(arms["v15"]), **{c: info[c] for c in COUNTERS})
        annotate(row, order, arms)
        score = large_scores if n==LARGE_N else scores
        yield {**row, **score(x, y, arms, task)}
        if i % 128 == 0:
            print(f"Wide and grouped tests {i}/640", flush=True)


def verify(data):
    path = Path(previous.__file__).parent/"evidence/wide_test.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError("Changed V15 wide archive")
    old = pd.read_csv(path, keep_default_na=False, float_precision="round_trip").set_index(KEY)
    expected = set(old.index) | set(product(SEEDS, BACKGROUND, NEW, TASKS))
    expected |= set(product(LARGE_SEEDS, BACKGROUND, NEW, TASKS))
    if len(expected) != 640 or len(data) != 640 or set(data[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete V16 synthetic coverage")
    replay = data.set_index(KEY).loc[old.index]
    for name in ("v8", "v15", "full"):
        for field in ("score", "k", "sources", "excess", "proxy", "retained_noise"):
            col = field+"_"+name
            if not np.allclose(replay[col], old[col], rtol=0., atol=EPS):
                raise ValueError(f"Changed historical control {col}")
    same = replay.k.eq(old.k)
    for arm in ("marginal", "F", "random"):
        if not np.allclose(replay.loc[same, "score_"+arm+"_v16"], old.loc[same, "score_"+arm+"_v15"],
                           rtol=0., atol=EPS):
            raise ValueError(f"Changed equal-width control {arm}")


def describe(d):
    lines = ["# V16 高维复测和整组删除试验", "",
             "前 384 组复用 [V15 的 4,096 列试验](../../triage_peer/evidence/wide_test.md)，"
             "重算并核对 V8、V15 和全特征的列数、来源与测试得分。另加两批各 128 组 256 列试验。"
             "训练集为 768 行或 6,144 行，分别用种子 889001 至 889016、889101 至 889116。"
             "在每批内配对密集与稀疏背景、分类与回归、弱信号与冗余代理。两批间不作配对推断。", "",
             "新增设计中，前八个主列的和除以 √8 记为 A，64 个独立弱源的和除以 8 记为 B。"
             "响应为 A + B 加独立噪声。第一种设计可观测全部 64 个弱源，第二种将每个弱源替换成 "
             "A/8 加 √(63/64) 倍的独立噪声，主列和响应保持不变。"
             "各基础变量均为独立标准正态，两个设计的每个弱列方差均为 1，与连续响应的协方差均为 1/8。"
             "给定全部主列后，只有前一种弱组仍提供信息。其余 184 列是背景噪声，稀疏背景以 97% 概率置零。"
             "列序打乱。种子内各条件共享随机变量。", "",
             "各组测试均为 768 行，仅用训练行选列和估计标准化参数。稀疏背景按 CSR 选列，F 使用对应的稠密表示。"
             "三个同宽基线直接使用 V16 列数，随机法按种子抽一次。最终岭回归含截距，斜率惩罚为训练行数的平方根。"
             "回归报告 R²，分类按响应符号划分，以零为阈值报告平衡准确率。"
             "全部恢复保留 V15 实际换入的列，补回所有纯删除列。结果只作事后分析，不参与决策或正式计时。", ""]
    table(lines, ["条件", "训练行", "背景", "指标", "组数", "V8 列数", "V15 列数", "V16 列数", *METHODS.values()], (
        [DESIGNS[design], n, bg, "R²" if task == "regression" else "平衡准确率", len(g),
         *(f"{g['k_'+m].mean():.2f}" for m in ("v8", "v15", "v16")),
         *(f"{g['score_'+m].mean():.5f}" for m in METHODS)]
        for (design, n, bg, task), g in d.groupby(["design","n_train","background","task"], sort=False)))
    groups = [("原 384 组", d[d.p.eq(previous.P)]),
              ("新增 768 行", d[d.p.eq(256) & d.n_train.eq(N_TRAIN)]),
              ("新增 6,144 行", d[d.n_train.eq(LARGE_N)]),
              *((f"{DESIGNS[key]}（{n} 行）", g)
                for (key,n),g in d.groupby(["design","n_train"], sort=False))]
    lines.extend(["## 与各方法的得分比较", "",
                  "胜平负均按 V16 减去相应对照计算，绝对差不超过 10⁻¹² 计平。", ""])
    table(lines, ["条件", "组数", "V15 缩列", "启动评估", "恢复组数",
                  *(label+" 胜 / 平 / 负" for m, label in METHODS.items() if m != "v16")], (
        [label, len(g), g.offered.gt(0).sum(), g.checked.sum(), g.restored.gt(0).sum(),
         *(wtl(g.score_v16-g["score_"+m]) for m in METHODS if m != "v16")]
        for label, g in groups))
    lines.extend(["## 恢复了哪些列", "",
                  "仅统计 V15 纯删除的列，分子为 V16 恢复数，分母为可恢复数。"
                  "来源计每个独立弱源首次被选中的列，额外重复测量另列。"
                  "原试验的前八列来自一个主源，新增试验的八个主列相互独立。", ""])
    table(lines, ["条件", "恢复 / 可恢复", "主列", "来源", "额外重复", "弱代理", "纯噪声"], (
        [label, f"{g.restored.sum()} / {g.offered.sum()}",
         *(f"{g['restored_'+f].sum()} / {g['offered_'+f].sum()}"
           for f in ("core", "sources", "excess", "proxy", "retained_noise"))]
        for label, g in groups))
    lines.extend(["## 复核整组恢复的测试收益", "",
                  "仅看 V15 缩列的配置。保留换列后，若把所有纯删除列加回会使测试得分提高，记为整组有益。"
                  "反之记为整组有害，持平不计入两类。部分恢复的效果可与整组不同。"
                  "最后一列直接比较 V16 和 V15 在该子集上的得分。", ""])
    table(lines, ["条件", "V15 缩列组数", "整组有益且恢复部分或全部 / 有益", "整组有害却恢复部分或全部 / 有害",
                  "V16 对 V15 胜 / 平 / 负"], (
        [label, len(g), f"{(up & restored).sum()} / {up.sum()}", f"{(down & restored).sum()} / {down.sum()}",
         wtl(g.score_v16-g.score_v15)]
        for label, scope in groups for g in [scope[scope.offered.gt(0)]]
        for diff, restored in [(g.score_restore-g.score_v15, g.restored.gt(0))]
        for up, down in [(diff.gt(EPS), diff.lt(-EPS))]))
    return "\n".join([*lines, "[逐组明细](wide_test.csv)", ""])


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate())
    verify(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder/"wide_test.csv", index=False)
    (folder/"wide_test.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} synthetic cases including {(len(SEEDS)+len(LARGE_SEEDS))*8} new paired designs.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
