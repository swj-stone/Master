"""Offline exhaustive first-exchange check. Never called by a timed selector."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.adaptive_peer.benchmark import CASES, panels, registry, v4
from research.adaptive_peer.report import BINS, EPS, load_arms, table
from research.fast_single.selector import PEERS, ROWS, _native_csr, _response, select_fast
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _matrix


def incumbent_scores(x, y, task, seed, rows, peers):
    """Preserve native rounding when two incumbents are effectively tied."""
    m, p = len(rows), x.shape[1]
    if p <= MAX_FEATURES:
        return select_fast(x, y, task=task, seed=seed)[1]["rank"]
    kernel = v4.prepare()
    target, sums, classes, energy = v4._target(kernel, y, rows, task)
    if sparse.issparse(x):
        x = _native_csr(x)
    x, rows, view = _matrix(x, rows)
    scores, cols = np.empty(p, dtype=float), np.empty(p, dtype=np.int64)
    peers = np.ascontiguousarray(peers, dtype=np.int64)
    k = kernel.fused(ct.byref(view), rows.ctypes.data, m, p, target.ctypes.data, classes,
                     sums.ctypes.data, peers.ctypes.data, energy, False, scores.ctypes.data,
                     cols.ctypes.data, (ct.c_int * 2)())
    if k <= 0:
        raise ValueError("Failed to reconstruct incumbent scores")
    return scores


def moments(x, y, task, seed, support=None):
    """Reconstruct all standardized columns, projected targets and V4 votes in NumPy."""
    n, p = x.shape
    m = min(n, 768 if p <= MAX_FEATURES else ROWS)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        v4.prepare().sample_rows(n, m, seed, rows.ctypes.data)
    target, _, classes, energy = _response(y, rows, task)
    Y = np.eye(classes)[target.astype(int)] if classes else target[:, None]
    Y = Y - Y.mean(axis=0)
    d = m + np.sqrt(m)
    sample = x[rows]
    z = np.array((sample.toarray() if sparse.issparse(sample) else sample).T,
                 order="C", dtype=float, copy=True)
    z -= z[:, :1].copy()
    z -= z.mean(axis=1, keepdims=True)
    norm = np.einsum("ij,ij->i", z, z)
    z *= np.sqrt((m / d) / np.where(norm > 0., norm, 1.))[:, None]
    u = z @ Y
    g = np.einsum("ij,ij->i", u, u)
    peers = (np.arange(p) if p <= MAX_FEATURES else
             np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False))
    conditional = np.zeros(p)
    for peer in peers:
        r = z @ z[peer]
        diff = u - r[:, None] * u[peer]
        vote = np.einsum("ij,ij->i", diff, diff) / (1. - r*r)
        vote[peer] = 0.
        conditional += vote
    rank = np.minimum(g, conditional / (len(peers) - np.isin(np.arange(p), peers)))
    if support is not None:
        native = incumbent_scores(x, y, task, seed, rows, peers)
        # A skipped outsider may carry an upper bound. Only incumbents
        # have exact native scores and can be used as replacement costs.
        if not np.allclose(rank[support], native[support], rtol=1.e-7, atol=1.e-8):
            raise ValueError("NumPy and native V4 scores disagree")
        rank[support] = native[support]
    return z, u, g, rank, m * energy / ((m - 1) * d)


def first_exchange(z, u, g, rank, noise, support, block=512):
    """Maximize the training credit over all feasible single pair exchanges."""
    inside = np.zeros(len(g), dtype=bool)
    inside[support] = True
    weak = support[np.lexsort((-support, rank[support]))][:2]
    if rank[~inside].max() > rank[weak[0]] + 1.e-8 * max(1., rank.max()):
        raise ValueError("Recomputed peer ranks disagree with V4's boundary")
    # Exact duplicates on the training sketch have identical pair scores.
    # Keep a separate representative for the weakest incumbent, since it
    # cannot be removed when it belongs to the pair. Ties use the first ID.
    representatives = {}
    for j in np.flatnonzero(np.any(z, axis=1)):
        representatives.setdefault((inside[j], j == weak[0], z[j].tobytes()), j)
    ids = np.fromiter(representatives.values(), dtype=int)
    del representatives
    outside = ids[~inside[ids]]
    best, pair = 0., None
    for a in range(0, len(outside), block):
        left = outside[a:a+block]
        zl, ul = z[left], u[left]
        for b in range(0, len(ids), block):
            right = ids[b:b+block]
            # A pair of outsiders needs both slots. A pair with a retained
            # member can displace the weakest column unless it IS that column.
            slots = np.where(inside[right] & (right != weak[0]), rank[weak[0]], rank[weak[1]])
            r = zl @ z[right].T
            cross = r * (ul @ u[right].T)
            valid = (cross < 0.) & (inside[right] | (left[:, None] < right))
            i, j = np.nonzero(valid)
            if not len(i):
                continue
            ga, gb = g[left[i]], g[right[j]]
            rr = r[i, j]**2
            extra = .5 * (rr*(ga+gb) - 2.*cross[i, j]) / (1. - rr) - noise
            q = np.minimum(ga, gb) + extra
            q[(extra <= 0.) | (q <= slots[j])] = 0.
            pos = q.argmax()
            proposal = (left[i[pos]], right[j[pos]])
            if q[pos] > best or (best > 0. and q[pos] == best and proposal < pair):
                best, pair = q[pos], proposal
    if pair is None:
        return support, (-1, -1), 0.
    drop = [j for j in weak if j not in pair][:2-int(inside[pair[1]])]
    cols = np.union1d(np.setdiff1d(support, drop), pair)
    if len(cols) != len(support):
        raise ValueError("Single-exchange width mismatch")
    return cols, pair, best


def median_abs_correlation(z, support):
    active = z[support]
    norm = np.linalg.norm(active, axis=1)
    active = active[norm > 0.] / norm[norm > 0., None]
    if len(active) < 2:
        return np.nan
    gram = active @ active.T
    return np.median(np.abs(gram[np.triu_indices(len(active), 1)]))


def evaluate(arms):
    for case, i, panel in registry.inputs(set(CASES)):
        row = arms["v4"].loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Different inputs at {i}")
        x = case.selection_X()
        base, _ = v4.select_v4(x, case.y, task=case.task, seed=case.seed)
        if panels.bench.digest(base) != row.cols_sha:
            raise ValueError(f"Different V4 selection at {i}")
        cols, pair, value = base, (-1, -1), 0.
        corr = corr_base = corr_random = np.nan
        if 2 <= len(base) < row.p:
            stats = moments(x, case.y, case.task, case.seed, base)
            cols, pair, value = first_exchange(*stats, base)
            if value > 0.:
                corr = median_abs_correlation(stats[0], list(pair))
            if row.cohort == "spectra":
                random = case.select_random(len(base))
                if panels.bench.digest(random) != arms["random_v3"].loc[i].cols_sha:
                    raise ValueError(f"Random support mismatch at {i}")
                corr_base = median_abs_correlation(stats[0], base)
                corr_random = median_abs_correlation(stats[0], random)
            del stats
        found = value > 0.
        score = float(case.score(*case.predict(cols))) if found else row.score
        if not np.isfinite(score):
            raise ValueError(f"Invalid first-exchange score at {i}")
        live = arms["v5"].loc[i]
        if live.exchanged and not found:
            raise ValueError(f"V5 exchanged columns but exhaustive check found no pair at {i}")
        yield dict(case_id=i, panel=panel, cohort=row.cohort, dataset=row.dataset, seed=row.seed, metric=row.metric,
                   p=row.p, k=row.k, feasible=found, a=pair[0], b=pair[1], credit=value,
                   v5_exchanged=int(live.exchanged), score_v4=row.score, score_v5=live.score,
                   abs_corr_one=corr, median_abs_corr_v4=corr_base, median_abs_corr_random=corr_random,
                   score_random_peer=arms["random_peer"].loc[i].score,
                   score_random=arms["random_v3"].loc[i].score, score_full=arms["full"].loc[i].score,
                   score_one=score, delta_one=score-row.score, delta_v5=live.score-row.score)


def describe(df):
    lines = ["# V5 是否漏掉符合换列条件的列对", "",
             "对每组重新计算训练样本上的 V4 投票。分块检查所有含未选列的列对，选择训练分数最高、能换入的第一对。"
             "保持列数不变，换入这一对后只拟合一次模型。无候选时沿用 V4 结果。测试标签只用于最后评分。", "",
             "可换指至少有一对满足增益、方向及可用位置三个条件。漏检指存在可换列对且 V5 未换列。"
             "最后两列仅在漏检组上统计穷举换一对相对 V4 的测试得分变化。得分差绝对值不超过 10⁻¹² 计平。", "",
             "此项诊断只检验第一次换列。它使用额外的二次搜索，独立于正式计时。漏检涵盖签名未观察到列变化、未提名和超出预算等情况。"
             "只要 V5 换过列就不计为漏检，无需命中最大训练分列对。原有列使用原生投票分数处理并列。"
             "同一替换类别下，训练抽样行完全相同的标准化列只保留索引最小的代表。不同列在完整训练集和测试集上仍可能有差异。"
             "训练分数最高的方案不构成测试得分的上界。", ""]
    bins = pd.cut(df.p, [0, 32, 128, 512, 2048, np.inf], labels=BINS)
    rows = []
    for label, group in [("全部", df), ("主实验", df[df.panel.eq("main")]),
                         ("补充实验", df[df.panel.ne("main")]),
                         *((name, df[bins.eq(name)]) for name in BINS)]:
        hit = group.v5_exchanged.gt(0)
        misses = group.loc[group.feasible & ~hit, "delta_one"]
        wins, losses = int((misses > EPS).sum()), int((misses < -EPS).sum())
        rows.append([label, len(group), int(group.feasible.sum()), int(hit.sum()), len(misses),
                     f"{wins} / {len(misses)-wins-losses} / {losses}",
                     f"{(misses >= .02-EPS).sum()} / {(misses <= -.02+EPS).sum()}"])
    table(lines, ["范围", "组数", "可换", "V5 换列", "漏检", "漏检组胜 / 平 / 负", "增 / 降至少 0.02"], rows)
    spectra = df.loc[df.cohort.eq("spectra")]
    lines.extend(["## 光谱回归的事后检查", "",
                  "第一轮计时中随机同伴在部分光谱任务上的变化较大，因此另列整组光谱结果。"
                  "前两列相关性仅统计删列配置，在训练抽样行上取已选非常量列之间的 Pearson 相关系数绝对值中位数，"
                  "再按数据集取中位数。最后六列为各配置的平均测试 R²。不同种子可能使用同一划分。", ""])
    table(lines, ["数据集", "组数", "V4 相关性", "随机选列相关性", "V4", "V5", "随机同伴", "穷举换一对", "同宽随机", "全特征"], (
          [name, len(g), f"{g.median_abs_corr_v4.median():.3f}", f"{g.median_abs_corr_random.median():.3f}",
           *(f"{g['score_' + label].mean():.4f}" for label in ("v4", "v5", "random_peer", "one", "random", "full"))]
          for name, g in spectra.groupby("dataset")))
    lines.extend(["[逐组核验及列索引（从 0 开始，−1 表示无可换列对）](diagnostic.csv)", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    folder = parser.parse_args().evidence
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate(load_arms(folder / "paired.csv"))).sort_values("case_id")
    if list(data.case_id) != sorted(CASES):
        raise ValueError("Incomplete coverage")
    data.to_csv(folder / "diagnostic.csv", index=False)
    (folder / "diagnostic.md").write_text(describe(data), encoding="utf8")
