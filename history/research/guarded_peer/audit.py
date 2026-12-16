"""Independent refits and fixed-count diagnostics outside the timed experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.selector import select_v9
from research.consensus_peer.test_selector import response
from research.guarded_peer.benchmark import COUNTS, panels, registry
from research.guarded_peer.report import EPS, load_arms, table, wtl
from research.guarded_peer.selector import select_v10
from research.guarded_peer.stress import SEEDS, contrast, small
from research.guarded_peer.test_selector import reference


def repeated(z, kept, added):
    """Incoming columns with a near-copy among survivors or earlier arrivals in ID order."""
    if not len(added):
        return 0
    similar = np.abs(z[:, added].T @ z[:, np.r_[kept, added]]) >= .95*len(z)
    earlier = np.arange(len(kept)+len(added)) < len(kept)+np.arange(len(added))[:, None]
    return int((similar & earlier).any(axis=1).sum())


def v9_order(z, anchors, target, base, final):
    """Order only the actual V9 exchanges by its original fixed residual gains."""
    m = len(z)
    ids = np.asarray(anchors)
    w = z[:, ids] @ np.sign(z[:, ids].T @ z[:, ids[0]])
    w -= w.mean()
    w *= np.sqrt(m)/np.linalg.norm(w)
    residual = target - np.outer(w, w @ target)/(m+np.sqrt(m))
    gain = np.sum((z.T @ residual)**2, axis=1)/(m+np.sqrt(m))
    drop = np.setdiff1d(base, final)
    add = np.setdiff1d(final, base)
    return drop[np.lexsort((-drop, gain[drop]))], add[np.lexsort((add, -gain[add]))]


def replay(arms):
    v = arms["v10"]
    active = set(v.index[v.adaptive.eq(1)])
    for case, i, panel in registry.inputs(active):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        x, trace = case.selection_X(), {}
        kw = dict(task=case.task, seed=case.seed)
        native, counts = select_v10(x, case.y, **kw)
        actual, details = reference(x, case.y, **kw, trace=trace)
        if (not np.array_equal(native, actual) or not details["adaptive"]
                or any(counts[key] != row[key] for key in COUNTS)
                or any(counts[key] != value for key, value in details.items())):
            raise ValueError(f"Path reconstruction failed at {i}")
        prior = select_v9(x, case.y, **kw)[0]
        base, rank, z = trace["base"], trace["rank"], trace["z"]
        if any(panels.bench.digest(cols) != arms[m].at[i, "cols_sha"]
               for m, cols in (("v4", base), ("v9", prior), ("v10", actual))):
            raise ValueError(f"Column mismatch at {i}")
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}

        def evaluate(cols):
            key = panels.bench.digest(cols)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(cols)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}")
            return cache[key]

        record = dict(case_id=i, panel=panel, cohort=row.cohort, dataset=row.dataset, metric=row.metric,
                      p=row.p, k=row.k, seed=row.seed, updates=row.updates, budget=row.budget,
                      fee=trace["fee"], noise=trace["noise"], v4=arms["v4"].at[i, "score"],
                      v6=arms["unadjusted"].at[i, "score"], v7=arms["v7"].at[i, "score"],
                      v9=arms["v9"].at[i, "score"], v10=row.score)
        for method, cols in (("v9", prior), ("v10", actual)):
            added = np.setdiff1d(cols, base)
            kept = np.intersect1d(cols, base)
            record["swaps_"+method] = len(added)
            record["copies_"+method] = repeated(z, kept, added)
            record["after_drop_"+method] = evaluate(kept)
        n = row.exchanged
        swaps = trace["swaps"]
        removed = np.array([j for j, _ in swaps], dtype=int)
        incoming = np.array([j for _, j in swaps], dtype=int)
        # A paired, retrospective comparison of two observed paths. Neither
        # selector receives the other's count during the formal benchmark.
        common = min(record["swaps_v9"], n)
        target = response(case.y, len(z), case.task, case.seed)
        drop9, add9 = v9_order(z, details["anchor_ids"], target, base, prior)
        record["matched_count"] = common
        for key, drop, add in (("v9", drop9, add9), ("v10", removed, incoming)):
            retained = np.setdiff1d(base, drop[:common])
            picked = np.union1d(retained, add[:common])
            if len(picked) != row.k:
                raise ValueError(f"Infeasible matched prefix at {i}")
            record["matched_copies_"+key] = repeated(z, retained, np.sort(add[:common]))
            record["matched_after_drop_"+key] = evaluate(retained)
            record["matched_"+key] = evaluate(picked)
            if len(drop) == common and abs(record[key] - record["matched_"+key]) > EPS:
                raise ValueError(f"Incorrect complete prefix for {key} at {i}")
        if (not np.array_equal(np.sort(incoming), np.setdiff1d(actual, base))
                or not np.array_equal(np.sort(removed), np.setdiff1d(base, actual))
                or not set(trace["fixed"]).issubset(actual)
                or not set(trace["pivots"]).issubset(actual)):
            raise ValueError(f"Inconsistent removals at {i}")
        free = np.setdiff1d(base, trace["fixed"])
        plain = free[np.lexsort((-free, rank[free]))[:n]]
        for name, drop, add in (("static_add", removed, trace["outside"][:n]),
                                ("static_drop", trace["weak"][:n], incoming),
                                ("vote_drop", plain, incoming)):
            control = np.union1d(np.setdiff1d(base, drop), add)
            if len(control) != row.k or len(np.setdiff1d(control, base)) != n:
                raise ValueError(f"Unmatched exchange count for {name} at {i}")
            record[name] = evaluate(control)
            record[name+"_changed"] = int(not np.array_equal(actual, control))
        # Include ordered column IDs for exact inspection. ID order is zero-based.
        for name, indices in (("fixed", trace["fixed"]), ("pivots", trace["pivots"]),
                              ("removed", removed), ("incoming", incoming)):
            record[name] = " ".join(str(j) for j in indices)
        record["newly_protected"] = int(np.sum(trace["final_cost"] > trace["noise"]))
        yield record


def contrast_paths():
    """Locate the stopping decision on the new 96 known-source problems."""
    for seed in SEEDS:
        for design, task, x, y, kind in contrast(seed):
            trace = {}
            _, details = reference(x[:small.N_TRAIN], y[:small.N_TRAIN], task, seed, trace=trace)
            if not details["adaptive"]:
                raise ValueError("Expected a detected group on the contrast panel")
            candidates = trace["outside"]
            winner = candidates[0] if len(candidates) else None
            yield dict(seed=seed, design=design, task=task, swaps=len(trace["swaps"]),
                       fixed_contrasts=int(np.isin(kind[trace["fixed"]], [1, 2]).sum()),
                       no_deletion=len(trace["weak"]) == 0,
                       eligible_incoming=winner is not None and trace["initial"][winner] > trace["fee"],
                       complementary=winner is not None and kind[winner] in (3, 4))


def describe(data, paths):
    lines = ["# 换列审计", "",
             f"V10 在 {len(data)} 组形成合成同伴。固定 V4 初选与抽样行，用增广最小二乘独立重拟合每一步，"
             "核对最终列集、代表列与七个计数。行列来自训练样本，测试标签只用于确定列集后的评分。"
             "下面的诊断不参与选择与计时。相同输入和列集使用已有得分，新列集调用原预测器。", "",
             "## 新列的重复与删列的影响", "",
             "以 V4 初选为共同起点。某一换入列与保留列或列号更小的换入列的样本相关系数绝对值至少为 0.95 时，"
             "将它记作近似重复。相关性按同一批标准化训练行计算。此定义只度量线性相似度。"
             "另以移除指定列后、尚未补入新列的模型检验删除的影响。删列后列数随删列数量改变，"
             "得分下降也可能受正则化和列数影响。两种方法的换列数不同，故同时列出换列总数与发生变化的配置数。", ""]
    table(lines, ["范围", "方法", "换列配置", "换入列数", "近似重复", "删后优 / 平 / 劣于 V4",
                  "删后降 ≥ 0.02", "补齐后优 / 平 / 劣于 V4", "补齐后降 ≥ 0.02"], (
        [s, key.upper(), len(g), int(g["swaps_"+key].sum()), int(g["copies_"+key].sum()),
         wtl(drop), int((drop <= -.02+EPS).sum()), wtl(net), int((net <= -.02+EPS).sum())]
        for s, block in (("全部触发", data), ("光谱", data[data.cohort.eq("spectra")]),
                         ("非光谱", data[data.cohort.ne("spectra")]))
        for key in ("v9", "v10") for g in [block[block["swaps_"+key].gt(0)]]
        for drop, net in [(g["after_drop_"+key]-g.v4, g[key]-g.v4)]))
    both = data[data.matched_count.gt(0)]
    lines.extend(["## V9 与 V10 换入相同数量", "",
                  "限于两版均相对 V4 换列的配置。每组采用两版换列数的较小值。V9 从实际换入列中按原残差增益降序、"
                  "从实际移出列中按同一增益升序截取，V10 按实际发生顺序取前若干对。"
                  "两版的选择器和停止规则均未改动。此项事后检验只比较共同长度的换列序列，不能代表全部配置。", ""])
    table(lines, ["范围", "配置", "各换入列数", "V9 / V10 近似重复", "仅删除 V10 胜 / 平 / 负",
                  "补齐后 V10 胜 / 平 / 负", "相对 V4 降 ≥ 0.02 的 V9 / V10 组数"], (
        [name, len(g), g.matched_count.sum(), f"{g.matched_copies_v9.sum()} / {g.matched_copies_v10.sum()}",
         wtl(g.matched_after_drop_v10-g.matched_after_drop_v9), wtl(g.matched_v10-g.matched_v9),
         f"{(g.matched_v9-g.v4 <= -.02+EPS).sum()} / {(g.matched_v10-g.v4 <= -.02+EPS).sum()}"]
        for name, g in (("共同换列", both), ("光谱", both[both.cohort.eq("spectra")]),
                        ("非光谱", both[both.cohort.ne("spectra")]))))
    g = data[data.swaps_v10.gt(0)]
    lines.extend(["## 固定换列数后再比较", "",
                  "只看 V10 合成同伴路径上实际换列的配置。三个对照分别固定移出的列，按第一步条件增益补齐，"
                  "或固定换入的列，按第一步的低成本顺序或原始 V4 低票顺序删除。"
                  "原始低票对照保留构造合成同伴的列。每个对照和 V10 删除相同数量、最终保留相同列数。"
                  "胜平负按 V10 得分减对照统计，绝对差不超过 10⁻¹² 计平。", ""])
    table(lines, ["对照", "配置", "列集不同", "V10 胜 / 平 / 负", "V10 增 / 降至少 0.02"], (
        [name, len(g), int(g[key+"_changed"].sum()), wtl(d),
         f"{(d>=.02-EPS).sum()} / {(d<=-.02+EPS).sum()}"]
        for key, name in (("static_add", "初始条件得分换入"), ("static_drop", "初始成本移出"),
                          ("vote_drop", "V4 低票移出")) for d in [g.v10-g[key]]))
    lines.extend(["## 同一配置上的得分变化", "",
                  "仅统计 V9 或 V10 改过初选的配置。得分在数据集与指标内部平均。删后表示尚未补齐。", ""])
    subset = data[data.swaps_v9.gt(0) | data.swaps_v10.gt(0)]
    table(lines, ["数据集", "指标", "配置", "V9 / V10 换列总数", "V4", "V9 删后", "V9", "V10 删后", "V10"], (
        [name, metric, len(sub), f"{sub.swaps_v9.sum()} / {sub.swaps_v10.sum()}",
         *(f"{sub[key].mean():.5f}" for key in ("v4", "after_drop_v9", "v9", "after_drop_v10", "v10"))]
        for (name, metric), sub in subset.groupby(["dataset", "metric"])))
    lines.extend(["## 已知信号的额外诊断", "",
                  "复算新生成的 96 组近似重复信号试验。计数单位为配置。保护两列指合成同伴包含两列带独立信号的"
                  "近似重复测量。首选互补列指初始外部候选中得分最高的是生成器植入的 C 类互补信号。"
                  "超过门槛仅比较换入收益与搜索成本，实际交换还要有可移出列并支付它的代价。", ""])
    table(lines, ["方向", "任务", "配置", "保护两列", "无可移出列", "首选超过门槛", "首选互补列", "实际换列"], (
        ["同向" if d == "aligned" else "反向", "分类" if t == "classification" else "回归",
         len(g), g.fixed_contrasts.eq(2).sum(), g.no_deletion.sum(), g.eligible_incoming.sum(),
         g.complementary.sum(), g.swaps.gt(0).sum()]
        for (d, t), g in paths.groupby(["design", "task"])))
    lines.extend(["[逐组列号与对照得分](audit.csv) · [停止原因](contrast_paths.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder / "paired.csv")
    active = arms["v10"].query("adaptive == 1")
    with threadpool_limits(1):
        data = pd.DataFrame(replay(arms))
        paths = pd.DataFrame(contrast_paths())
    if data.case_id.duplicated().any() or set(data.case_id) != set(active.index):
        raise ValueError("Incomplete independent audit")
    data.to_csv(folder / "audit.csv", index=False)
    paths.to_csv(folder / "contrast_paths.csv", index=False)
    (folder / "audit.md").write_text(describe(data, paths), encoding="utf8")
    print(f"Reconstructed {len(data)} active cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
