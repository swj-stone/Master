"""Verify conditional group gains and measure the contribution of each decision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.group_peer.benchmark import panels, registry
from research.group_peer.report import EPS, load_arms, table, wtl
from research.group_peer.selector import COUNTERS, PRICE, select_v16
from research.group_peer.verify import direct


LABELS = {"v16": "V16", "v8": "V8", "v15": "V15", "restore": "全部恢复",
          "budget": "仅成本筛查", "forced": "去掉成本门槛",
          "binary": "只能全删或全留", "lower": "价格减半", "higher": "价格加倍",
          "truncated": "V8 同宽截断"}


def candidate(t, d, scale=1., allow_half=True):
    # Order by increasing deletion count. Keep the first minimizer on ties.
    full = np.sort(t["ids"])
    if t["gain"] is None:
        return full
    g, reward = t["gain"], t["rewards"]
    options = [(0., 0)]
    if d//2 and allow_half:
        options.append((g[2]-scale*reward[0], d//2))
    options.append((g[1]+g[2]-scale*reward[1], d))
    _, drop = min(options)
    return np.sort(t["ids"][:len(full)-drop])


def check(X, y, kind, row, t, cols):
    m, w = len(t["rows"]), row.offered//2
    fit, extra = t["rows"], t["group_rows"]
    validation = t.get("validation", np.empty(0, dtype=np.int64))
    all_ids = np.concatenate((fit, validation, extra))
    if (len(np.unique(all_ids)) != len(all_ids) or m != 384 or len(extra) != row.n_group
            or len(validation) != row.n_validation or all_ids.min() < 0 or all_ids.max() >= len(y)):
        raise ValueError(f"Non-disjoint or incorrect sample at {row.name}")
    direct_g = direct(X, y, kind, fit, extra, t["ids"], len(t["narrow"]), w)
    error = 0.
    if direct_g is not None:
        np.testing.assert_allclose(direct_g, t["gain"], atol=1.e-8, rtol=1.e-8)
        error = np.max(np.abs(direct_g-t["gain"]))
    elif t["gain"] is not None:
        raise ValueError(f"Degenerate target mismatch at {row.name}")
    # Evaluate the operation model by subtraction, independently of saving().
    n, k, p, c = row.n_train, len(t["base"]), row.p, t["c"]
    rho = min(1., X.nnz/(n*p)) if hasattr(X, "nnz") else 1.
    def work(u):
        return n*(rho**2*u**2+rho*u*(1+c))
    denom = m*p*(10+c)+work(k)
    expected = [PRICE*(work(k)-work(k-z))/denom for z in (w, row.offered)]
    np.testing.assert_allclose(expected, t["rewards"], atol=1.e-12)
    direct_plan = candidate({**t, "gain": direct_g, "rewards": expected}, row.offered)
    np.testing.assert_array_equal(direct_plan, cols)
    return error


def evaluate(arms):
    v = arms["v16"]
    digest = panels.bench.digest
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired input at {i}")
        X = case.selection_X()
        kw = dict(task=case.task, seed=case.seed)
        t = {}
        cols, info = select_v16(X, case.y, **kw, trace=t)
        if any(row[c] != info[c] for c in COUNTERS) or digest(cols) != row.cols_sha:
            raise ValueError(f"V16 did not reproduce at {i}")
        d = row.offered
        variants = {}
        result = dict(case_id=i, dataset=row.dataset, metric=row.metric, task=row.task, p=row.p,
                      n_train=row.n_train, full=arms["full"].at[i,"score"],
                      **{key: info[key] for key in COUNTERS})
        if d:
            if digest(t["narrow"]) != arms["v15"].at[i,"cols_sha"] or digest(t["base"]) != arms["v8"].at[i,"cols_sha"]:
                raise ValueError(f"Invalid V8 / V15 support at {i}")
            before = t["narrow"]
            swapped = t.get("removed", np.empty(0, dtype=np.int64))
            old = swapped[(t["mask"] & (1 << np.arange(len(swapped)))) != 0]
            pool = np.setdiff1d(t["base"], np.union1d(before, old))
            restore = np.union1d(before, pool)
            if len(pool) != d or len(restore) != len(t["base"]):
                raise ValueError(f"Missing pure deletions at {i}")
            variants["restore"] = restore
            variants["budget"] = before if row.checked else restore
            variants["forced"] = select_v16(X, case.y, **kw, overhead=0.)[0]
            order = np.lexsort((t["base"], -t["scores"]))
            variants["truncated"] = np.sort(t["base"][order[:len(cols)]])
            result.update(expected_work=t["opportunity"], min_work=t["budget"],
                          reward_half=t["rewards"][0], reward_all=t["rewards"][1])
            if row.checked:
                np.testing.assert_array_equal(np.sort(t["ids"]), restore)
                np.testing.assert_array_equal(variants["forced"], cols)
                error = check(X, case.y, case.task, row, t, cols)
                g = t["gain"]
                result.update(error=error, gain_core=g[0] if g is not None else np.nan,
                              gain_half=g[2] if g is not None else np.nan,
                              gain_all=g[1]+g[2] if g is not None else np.nan)
                variants.update(binary=candidate(t, d, allow_half=False),
                                lower=candidate(t, d, .5), higher=candidate(t, d, 2.))
            else:
                np.testing.assert_array_equal(restore, cols)
                variants.update(binary=cols, lower=cols, higher=cols)
        else:
            variants["truncated"] = t.get("base", cols)
        # Keep all model predictions downstream of the choice of columns.
        cache = {a.at[i, "cols_sha"]: a.at[i, "score"] for a in arms.values()}
        for name in LABELS:
            if name in arms:
                key, size = arms[name].at[i,"cols_sha"], arms[name].at[i,"k"]
            else:
                chosen = variants.get(name, cols)
                key, size = digest(chosen), len(chosen)
                if key not in cache:
                    cache[key] = float(case.score(*case.predict(chosen)))
            if not np.isfinite(cache[key]):
                raise ValueError(f"Nonfinite result at {i}, {name}")
            result.update({name: cache[key], "k_"+name: size, "changed_"+name: int(key != row.cols_sha)})
        yield result


def describe(data):
    a = data[data.offered.gt(0)]
    check = data[data.checked.eq(1)]
    valid = check.dropna(subset=["gain_all"])
    lines = ["# V16 整组删除的复算和消融", "",
             f"重放 {len(data)} 组，V15 在 {len(a)} 组建议缩宽。V16 启动 {len(check)} 次组评估。"
             f"其中 {len(valid)} 次有可用的复核目标。"
             "逐组检查初选、换列复核与组评估三份样本行号互斥。独立构造三组的预测矩阵，"
             "用最小二乘逐个重拟合嵌套模型并比较残差平方和。"
             f"归一化收益最大绝对误差为 {check.error.max():.3g}，复算决策与正式支持集一致。", "",
             "全部恢复保留 V15 的换列决定，补回所有纯删除列。仅成本筛查对通过成本与样本门槛的配置直接执行 V15 删除。"
             "去掉成本门槛仍要求训练行足够。全删或全留去掉中间宽度。价格减半和加倍只调整 V16 工作量的价值。"
             "同宽截断按 V8 原投票取前 K16 列，在 V8 已启动重排且 V15 未缩宽时直接沿用 V8。"
             "相同列集复用同一配置的预测得分，其他配置重新训练。以下各项不计时。", ""]
    subsets = [("全部",data), ("V15 拟缩宽",a), ("实际复核",check), ("回归",data[data.task.eq("regression")]),
               ("分类",data[data.task.ne("regression")]), ("超过 2,048 列",data[data.p.gt(2048)]),
               ("至少 5,000 行",data[data.n_train.ge(5000)])]
    table(lines, ["范围","方案","组数","与 V16 异列","较 V8 少选合计","对 V8 胜 / 平 / 负",
                  "较 V8 升 / 降至少 0.02","删列且对全特征保分","V16 对该方案胜 / 平 / 负"], (
        [title, label, len(g), g["changed_"+key].sum(), (g.k_v8-g["k_"+key]).sum(), wtl(d),
         f"{d.ge(.02-EPS).sum()} / {d.le(-.02+EPS).sum()}",
         (g["k_"+key].lt(g.p) & (g.full-g[key]).le(.02+EPS)).sum(), wtl(g.v16-g[key])]
        for title,g in subsets if len(g) for key,label in LABELS.items() for d in [g[key]-g.v8]))
    lines.extend(["## 训练估计能否识别完整尾部的价值", "",
                  "仅对复核目标有变异的组，后两列比较在测试集上恢复全部尾部和执行 V15 的得分。"
                  "相关性用估计收益和测试增量的平均秩计算。最终列集涉及部分恢复时，只评估整组恢复的反事实。"
                  "测试分数没有进入选择器。", ""])
    table(lines, ["范围","组数","估计增益中位数","整组恢复胜 / 平 / 负","Spearman 相关"], (
        [label,len(g),f"{g.gain_all.median():.6f}",wtl(d),
         f"{g.gain_all.rank().corr(d.rank()):+.3f}" if d.nunique()>1 and g.gain_all.nunique()>1 else "—"]
        for label,g in (("全部复核",valid), ("执行全部删除",valid[valid.deleted.eq(valid.offered)]),
                        ("部分恢复",valid[valid.deleted.gt(0) & valid.deleted.lt(valid.offered)]),
                        ("全部恢复",valid[valid.deleted.eq(0)]),
                        ("回归",valid[valid.task.eq("regression")]), ("分类",valid[valid.task.ne("regression")]))
        if len(g) for d in [g.restore-g.v15]))
    lines.extend(["## 相对 V8 改善或下降至少 0.02 的配置", "",
                  "只要 V15 或 V16 任一版本在该配置与 V8 相差至少 0.02 就列出。", ""])
    table(lines, ["编号","数据集","指标","V15 要删","实际删除","复核","V8","V15","V16","全特征","V16 减 V8"], (
        [r.case_id,r.dataset,r.metric,r.offered,r.deleted,r.checked,
         *(f"{v:.6f}" for v in (r.v8,r.v15,r.v16,r.full)),f"{r.v16-r.v8:+.6f}"]
        for r in data.itertuples() if max(abs(r.v15-r.v8),abs(r.v16-r.v8))>=.02-EPS))
    return "\n".join([*lines, "[明细](audit.csv)", ""])


def run(folder):
    arms = load_arms(folder/"paired.csv")
    with threadpool_limits(1):
        data = pd.DataFrame(evaluate(arms)).sort_values("case_id")
    if list(data.case_id) != list(arms["v16"].index):
        raise ValueError("Incomplete audit")
    data.to_csv(folder/"audit.csv", index=False)
    (folder/"audit.md").write_text(describe(data), encoding="utf8")
    print(f"Replayed {len(data)} decisions and checked {data.checked.sum()} group evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
