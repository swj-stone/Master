"""Untimed confirmation of the PRESS calculations, screening ablations and held-out changes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from research.guarded_peer.sensitivity import primary_cost
from research.press_peer.benchmark import COUNTS, panels, registry
from research.press_peer.report import EPS, load_arms, table, wtl
from research.press_peer.selector import DEFAULT_Z, select_v13


def refit(x, y, task, trace):
    """Direct, fixed-design hat diagonals, one complete system per comparator."""
    rows, context = trace["validation"], trace["context"]
    target, m = y[rows], len(rows)
    if task == "classification":
        labels, code = np.unique(target, return_inverse=True)
        response = np.eye(len(labels))[code]
    else:
        response = np.asarray(target, dtype=float)[:, None]
        response = response-response[0]
        sd = response.std()
        if sd:
            response /= sd
    required = np.r_[context, trace["removed"], trace["incoming"]]
    sample = x[rows][:, required]
    z = np.asarray(sample.toarray() if sparse.issparse(sample) else sample, dtype=float)
    z = z-z[0]
    z -= z.mean(axis=0)
    sd = np.sqrt((z*z).mean(axis=0))
    z = np.divide(z, sd, out=np.zeros_like(z), where=sd>0)
    base = np.column_stack((np.ones(m), z[:, :len(context)]))

    def loss(a):
        gram = a.T @ a
        gram[1:, 1:] += np.sqrt(m)*np.eye(a.shape[1]-1)
        projection = np.linalg.solve(gram, a.T)
        diag = (a*projection.T).sum(axis=1)
        err = response - a @ (projection @ response)
        return (err*err).sum(axis=1)/(1-diag)**2

    initial = loss(base)
    r = len(trace["removed"])
    numbers = []
    for i in range(r):
        old, add = (loss(np.column_stack((base, z[:, len(context)+i+offset]))) for offset in (0, r))
        numbers.append([v for d in (old-add, initial-add) for v in (d.sum(), d.std(ddof=1)*np.sqrt(m))])
    return np.array(numbers)


def replace(trace, mask):
    return np.union1d(np.setdiff1d(trace["base"], trace["removed"][mask]), trace["incoming"][mask])


def propose(diagnostics, m, margin):
    return np.all(diagnostics[:, ::2] > 1.e-10*m + margin*diagnostics[:, 1::2], axis=1)


def replay(arms, proposals):
    active = arms["v13"]
    wanted = set(active.index[active.proposed.gt(0)])
    for case, i, panel in registry.inputs(wanted):
        row = active.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Different input at {i}")
        x, trace = case.selection_X(), {}
        kw = dict(task=case.task, seed=case.seed)
        cols, info = select_v13(x, case.y, trace=trace, **kw)
        if (any(info[k]!=row[k] for k in COUNTS) or panels.bench.digest(cols)!=row.cols_sha or
                panels.bench.digest(trace["base"])!=arms["v4"].at[i,"cols_sha"]):
            raise ValueError(f"Changed replay result at {i}")
        m, n = len(trace["validation"]), info["proposed"]
        if (len(np.unique(trace["validation"])) != m or info["fresh"] !=
                int(not len(np.intersect1d(trace["rows"], trace["validation"])))):
            raise ValueError(f"Unexpected overlap at {i}")
        d = refit(x, case.y, case.task, trace)
        error = np.max(abs(d-trace["diagnostics"]))
        np.testing.assert_allclose(d, trace["diagnostics"], rtol=1.e-8, atol=1.e-8, err_msg=f"Case {i}")
        keep = propose(d, m, DEFAULT_Z)
        if not np.array_equal(replace(trace, keep), cols):
            raise ValueError(f"PRESS decision differs at {i}")
        cache = {g.at[i,"cols_sha"]:g.at[i,"score"] for g in arms.values()}

        def test(ids):
            if len(ids)!=row.k or not np.array_equal(ids, np.unique(ids)):
                raise ValueError(f"Width mismatch at {i}")
            key = panels.bench.digest(ids)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(ids)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}")
            return cache[key]

        # Measure each proposed exchange in isolation, at the same K and
        # with the final predictor. These scores never feed back into search.
        initial = arms["v4"].at[i, "score"]
        for t, decision in enumerate(keep):
            single = test(replace(trace, [t]))
            proposals.append(dict(case_id=i, dataset=row.dataset, t=t, removed=trace["removed"][t],
                                  incoming=trace["incoming"][t], fresh=row.fresh, generated=int(row.generated>0),
                                  delta_pair=d[t,0], se_pair=d[t,1], delta_base=d[t,2],
                                  se_base=d[t,3], accepted=int(decision), score_v4=initial,
                                  score_single=single, test_delta=single-initial))

        # Every proposal is disjoint. Margins and caps are diagnostics, not new defaults.
        unfiltered = replace(trace, np.ones(n, dtype=bool))
        legacy = select_v13(x, case.y, wide=0, **kw)[0]
        if row.base_swaps and (panels.bench.digest(unfiltered)!=arms["v12"].at[i,"cols_sha"]
                               or not np.array_equal(legacy, cols)):
            raise ValueError(f"Different V12 proposal set at {i}")
        if row.generated and not np.array_equal(legacy, trace["base"]):
            raise ValueError(f"Unexpected legacy exchange at {i}")
        same = select_v13(x, case.y, reuse=True, **kw)[0] if row.fresh else cols
        rec = dict(case_id=i, dataset=row.dataset, metric=row.metric, k=row.k, p=row.p,
                   n_train=row.n_train, n_test=row.n_test, **{k:info[k] for k in COUNTS},
                   max_abs_error=error, v4=arms["v4"].at[i,"score"], v8=arms["v8"].at[i,"score"],
                   v12=arms["v12"].at[i,"score"], v13=row.score, full=arms["full"].at[i,"score"],
                   no_press=test(unfiltered), no_wide=test(legacy), reuse=test(same),
                   dropped=arms["v4"].at[i,"score"])
        # Only the intermediate deletion has fewer than K columns.
        retained = np.setdiff1d(trace["base"], trace["removed"][keep])
        if keep.any():
            rec["dropped"] = float(case.score(*case.predict(retained)))
        if not np.isfinite(rec["dropped"]):
            raise ValueError(f"Invalid deletion-only score at {i}")
        for name, mask in (("pair_only", d[:,0] > 1.e-10*m), ("half", propose(d,m,.5)),
                           ("one", propose(d,m,1.)), ("first", keep & (keep.cumsum()<=1))):
            rec[name] = test(replace(trace, mask))
            rec["n_"+name] = int(mask.sum())
        yield rec


def describe(data, pairs):
    lines = ["# V13 留一误差复算与消融", "",
             f"在 {len(data)} 个有提案的配置上，独立构造局部模型的正规方程，包含不受惩罚的截距。"
             "分别求解共同列、共同列加原列、共同列加新列三个设计的拟合值和帽子矩阵对角线。"
             "原生实现使用逐列秩一更新。"
             f"对 {data.proposed.sum()} 对提案，两个留一误差差值及其尺度的最大绝对误差为 "
             f"{data.max_abs_error.max():.3g}，所有去留决定及最终列集一致。"
             "重新核对复核样本与搜索样本是否重叠。计算拟合残差时固定选列结果、标准化尺度和惩罚。", "",
             "下表只看有提案的配置。未提案时所有消融与 V13 相同。"
             "对照变体不参与正式计时。所有列集由训练数据确定，评分时遇到已核验的相同列集复用得分，"
             "新列集重新训练。最后一列为实际删列且得分距全特征不低于 −0.02 的组数。", ""]
    table(lines, ["范围", "对照", "组数", "V13 胜 / 平 / 负", "提升 / 下降至少 0.02", "保分 V13 / 对照"], (
        [label, title, len(g), wtl(d), f"{(d>=.02-EPS).sum()} / {(d<=-.02+EPS).sum()}",
         f"{ok(g.v13)} / {ok(g[name])}"]
        for label, g in (("全部提案", data), ("原 V12 提案", data[data.base_swaps.gt(0)]),
                         ("高维新增", data[data.generated.gt(0)]), ("独立行", data[data.fresh.eq(1)]),
                         ("复用行", data[data.fresh.eq(0)]))
        if len(g)
        for name, title in (("v4", "初选"), ("v8", "V8"), ("v12", "V12"), ("no_press", "接受全部提案"),
                            ("no_wide", "仅复核 V12"), ("reuse", "复用搜索行"), ("pair_only", "只与旧列比较"),
                            ("half", "0.5 倍裕量"), ("one", "1 倍裕量"), ("first", "只接受首个通过提案"))
        for d in [g.v13-g[name]]
        for ok in [lambda s: (g.k.lt(g.p) & (g.full-s).le(.02+EPS)).sum()]))
    lines.extend(["## 单独换入一列能否提高最终模型的测试得分", "",
                  "在 V4 初选集上只执行一对交换并重新评价最终预测器。每对都从相同初选出发。"
                  "表中胜平负为单对交换与初选的测试得分比较，按提案数计，"
                  "同一配置中各对结果可能相关，不能直接相加得到组合收益。"
                  "保留和拒绝的分组由训练数据预先确定。", ""])
    table(lines, ["来源", "复核行", "决定", "提案", "单独胜 / 平 / 负", "升 / 降至少 0.02"], (
        ["扩展" if wide else "V12", "独立" if fresh else "复用", "接受" if accepted else "拒绝",
         len(g), wtl(g.test_delta),
         f"{(g.test_delta>=.02-EPS).sum()} / {(g.test_delta<=-.02+EPS).sum()}"]
        for (wide, fresh, accepted), g in pairs.groupby(["generated","fresh","accepted"])))
    lines.extend(["## 得分变化较大的配置", "",
                  "按相对 V8 或 V12 的绝对得分差至少 0.02 筛选。初选为 V4，仅删除一栏移除 V13 接受的原列，"
                  "此时预测器宽度也改变。仅展示有提案的配置。", ""])
    table(lines, ["编号", "数据集", "指标", "提案", "接受", "初选", "仅删除", "V8", "V12", "V13", "全收", "全特征"], (
        [r.case_id, r.dataset, r.metric, r.proposed, r.accepted,
         *(f"{v:.5f}" for v in (r.v4, r.dropped, r.v8, r.v12, r.v13, r.no_press, r.full))]
        for r in data.itertuples() if max(abs(r.v13-r.v12), abs(r.v13-r.v8)) >= .02-EPS))
    lines.extend(["[配置与消融得分](audit.csv) · [逐对复核](proposals.csv) · [选列成本](cost.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    proposals = []
    with threadpool_limits(1):
        data = pd.DataFrame(replay(arms, proposals)).sort_values("case_id")
    v = arms["v13"]
    if list(data.case_id)!=list(v.index[v.proposed.gt(0)]) or len(proposals)!=v.proposed.sum():
        raise ValueError("Incomplete PRESS audit")
    pd.DataFrame(primary_cost(folder, arms)).to_csv(folder/"cost.csv", index=False)
    data.to_csv(folder/"audit.csv", index=False)
    pairs = pd.DataFrame(proposals)
    pairs.to_csv(folder/"proposals.csv", index=False)
    (folder/"audit.md").write_text(describe(data, pairs), encoding="utf8")
    print(f"Verified {len(data)} screens, {len(proposals)} pair decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
