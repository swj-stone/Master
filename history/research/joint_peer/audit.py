"""Check every proposed objective by direct ridge fitting and full enumeration."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.joint_peer.benchmark import panels, registry
from research.joint_peer.report import EPS, load_arms, table, wtl
from research.joint_peer.selector import COUNTERS, select_v14
from research.joint_peer.verify import reference, subset_scores
from research.press_peer.audit import replace


def evaluate(arms, pairs):
    v = arms["v14"]
    for case, i, panel in registry.inputs(set(v.index[v.proposed.gt(0)])):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        x = case.selection_X()
        kw = dict(task=case.task, seed=case.seed)
        trace = {}
        cols, info = select_v14(x, case.y, trace=trace, **kw)
        exhaustive, raw = select_v14(x, case.y, prune=False, **kw)
        independent, plain = select_v14(x, case.y, joint=False, **kw)
        q = row.proposed
        if (panels.bench.digest(cols) != row.cols_sha
                or panels.bench.digest(trace["base"]) != arms["v8"].at[i, "cols_sha"]
                or not np.array_equal(cols, exhaustive) or raw["pruned"]
                or any(info[k] != row[k] for k in COUNTERS)
                or len(np.unique(trace["validation"])) != info["n_validation"]
                or len(np.intersect1d(trace["rows"], trace["validation"]))):
            raise ValueError(f"Inconsistent validation data or selections at {i}")
        matrix, mask = trace["matrix"], trace["mask"]
        keep = (mask & (1 << np.arange(q))) != 0
        diagonal = matrix.diagonal() > 0.
        if (not np.array_equal(replace(trace, keep), cols)
                or not np.array_equal(replace(trace, diagonal), independent)):
            raise ValueError(f"Incorrect exchange set at {i}")
        exact = reference(x, case.y, case.task, trace)
        approx = subset_scores(matrix)
        np.testing.assert_allclose(approx, exact, atol=1.e-8, rtol=1.e-8, err_msg=f"Case {i}")
        if not np.isclose(exact.max(), exact[mask], atol=1.e-8, rtol=1.e-8):
            raise ValueError(f"Suboptimal subset at {i}")

        # Post hoc comparisons on the archived split. No feedback to search.
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}
        def score(flags):
            chosen = replace(trace, flags)
            if len(chosen) != row.k:
                raise ValueError(f"Unequal widths at {i}")
            key = panels.bench.digest(chosen)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(chosen)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Invalid score at {i}")
            return cache[key]

        control = arms["v8"].at[i, "score"]
        for t in range(q):
            toggle = keep.copy()
            toggle[t] = not toggle[t]
            # Positive signs mean improvement when inserting the new column.
            marginal = score([t]) - control
            conditional = (row.score - score(toggle)) * (1 if keep[t] else -1)
            pairs.append(dict(case_id=i, dataset=row.dataset, metric=row.metric,
                              removed=trace["removed"][t], incoming=trace["incoming"][t],
                              accepted=int(keep[t]), independent=int(diagonal[t]),
                              validation=matrix[t,t], test_delta=marginal, conditional=conditional))
        best_single = np.zeros(q, dtype=bool)
        if diagonal.any():
            best_single[np.argmax(matrix.diagonal())] = True
        yield dict(case_id=i, dataset=row.dataset, p=row.p, k=row.k, metric=row.metric,
                   n_train=row.n_train, **{k: info[k] for k in COUNTERS},
                   candidates=(1<<q)-1, mask=mask, max_error=np.max(abs(exact-approx)),
                   test_loss_vs_full=arms["full"].at[i, "score"]-row.score,
                   n_independent=plain["accepted"], changed=int(not np.array_equal(keep, diagonal)),
                   independent=score(diagonal), first=score(best_single),
                   accept_all=score(np.ones(q, dtype=bool)), v14=row.score,
                   **{a: arms[a].at[i, "score"] for a in ("v8", "v12", "v13", "full")})


def describe(data, pairs):
    lines = ["# V14 联合决策复算与消融", "",
             f"共有 {len(data)} 组提出 {len(pairs)} 对新的交换。所有复核行均与提案搜索行分离。"
             "对每组分别用正规方程重拟合共同列及逐个增加一列的岭模型，在复核行上计算预测，"
             "枚举包括空集的全部子集并直接求残差平方和。"
             f"非空组合共 {data.candidates.sum():,} 个，原生算法剪去 {data.pruned.sum():,} 个。"
             f"直接计算与二次目标的最大绝对差为 {data.max_error.max():.3g}，"
             "原生结果均达到直接计算的最大值（容差 10⁻⁸），在原生实现中关闭剪枝后列集完全相同。", "",
             "各项消融只影响新提案的取舍。独立选择按对角线正值逐个接受，"
             "最佳单对只保留对角线最高且为正的一项。对照与 V14 的保留列数相同。"
             "测试得分只用于事后分析，重新遇到相同列集时复用已核验得分。此处不计时。", ""]
    table(lines, ["范围", "对照", "组数", "V14 胜 / 平 / 负", "升 / 降至少 0.02", "删列且保分 V14 / 对照"], (
        [label, title, len(g), wtl(d), f"{(d>=.02-EPS).sum()} / {(d<=-.02+EPS).sum()}",
         f"{ok(g.v14)} / {ok(g[key])}"]
        for label, g in (("全部提案", data), ("多对", data[data.proposed.gt(1)]),
                         ("受联合项影响", data[data.changed.eq(1)]), ("超过 2,048 列", data[data.p.gt(2048)]))
        if len(g)
        for key, title in (("v8","V8"), ("v13","V13"), ("independent","逐对判断"),
                           ("first","最佳单对"), ("accept_all","接受全部提案"))
        for d in [g.v14-g[key]]
        for ok in [lambda s: (g.k.lt(g.p) & (g.full-s).le(.02+EPS)).sum()]))
    lines.extend(["## 逐对换列", "",
                  "单独测试只在 V8 列集上换入这一列。条件测试固定其余决策，只切换这一对的去留。"
                  "两者均按换入新列后得分减去保留原列时得分的方向报告。每组中的多次比较共享测试样本。", ""])
    table(lines, ["V14 决策", "逐对决策", "对数", "单独胜 / 平 / 负", "条件胜 / 平 / 负",
                  "条件升 / 降至少 0.02"], (
        [("拒绝","接受")[a], ("拒绝","接受")[b], len(g), wtl(g.test_delta), wtl(g.conditional),
         f"{(g.conditional>=.02-EPS).sum()} / {(g.conditional<=-.02+EPS).sum()}"]
        for (a,b), g in pairs.groupby(["accepted","independent"])))
    lines.extend(["## 改变 V8 列集或联合判断影响选择的配置", "", "按配置编号排序，列出测试得分。", ""])
    table(lines, ["编号","名称","指标","提案","接受","V8","V13","逐对判断","V14","全特征","V14 减 V8"], (
        [r.case_id, r.dataset, r.metric, r.proposed, r.accepted,
         *(f"{s:.6f}" for s in (r.v8,r.v13,r.independent,r.v14,r.full)), f"{r.v14-r.v8:+.6f}"]
        for r in data.itertuples() if r.accepted or r.changed))
    lines.extend(["[逐组明细](audit.csv) · [逐对明细](proposals.csv)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    records = []
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate(arms, records)).sort_values("case_id")
    pairs = pd.DataFrame(records).sort_values("case_id", kind="stable")
    v = arms["v14"]
    if list(data.case_id)!=list(v.index[v.proposed.gt(0)]) or len(pairs)!=v.proposed.sum():
        raise ValueError("Incomplete subset audit")
    data.to_csv(folder/"audit.csv", index=False)
    pairs.to_csv(folder/"proposals.csv", index=False)
    (folder/"audit.md").write_text(describe(data, pairs), encoding="utf8")
    print(f"Verified {len(data)} configurations and {len(pairs)} new exchanges.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
