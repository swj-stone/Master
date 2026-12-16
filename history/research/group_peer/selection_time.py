"""Isolated selector timing with randomized forward/backward blocks."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.group_peer.selector import select_v16
from research.group_peer.benchmark import panels, registry
from research.group_peer.report import load_arms, table
from research.triage_peer.selector import select_v15


OPS = dict(v8=select_v8, v15=select_v15, v16=select_v16,
           skip=partial(select_v16, overhead=1.e30), forced=partial(select_v16, overhead=0.))
BLOCKS = 6


def measure(arms):
    v = arms["v16"]
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        target = {}
        for name, op in OPS.items():
            cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
            if name in arms and panels.bench.digest(cols) != arms[name].at[i, "cols_sha"]:
                raise ValueError(f"Different selection at {i}, {name}")
            target[name] = cols
        if (len(target["skip"]) != len(target["v8"])
                or row.checked and not np.array_equal(target["forced"], target["v16"])
                or not row.checked and not np.array_equal(target["skip"], target["v16"])):
            raise ValueError(f"Unexpected ablation at {i}")
        rng = np.random.default_rng([887390, i])
        for block in range(BLOCKS):
            forward = list(rng.permutation(list(OPS)))
            for position, name in enumerate(forward+forward[::-1]):
                op = OPS[name]
                start = perf_counter_ns()
                cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
                elapsed = perf_counter_ns() - start
                if elapsed <= 0 or not np.array_equal(cols, target[name]):
                    raise ValueError(f"Timing check failed at {i}, {name}")
                yield dict(case_id=i, method=name, block=block, position=position, elapsed_ns=elapsed)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    v = arms["v16"]
    with threadpool_limits(1):
        raw = pd.DataFrame(measure(arms))
    pairs = raw.groupby(["case_id", "method"])
    if (len(raw)!=len(v)*2*BLOCKS*len(OPS) or not pairs.size().eq(2*BLOCKS).all()
            or raw.duplicated(["case_id", "block", "position"]).any()):
        raise ValueError("Incomplete paired timing")
    cases = v[["dataset","p","k","n_train","offered","checked","n_group","deleted"]].join(
        pairs.elapsed_ns.median().unstack()/1e6)
    if cases.isna().any().any():
        raise ValueError("Missing times")
    lines = ["# V16 单独测量选列时间", "",
             "不训练预测器。每组预热五种选择器，随后按六套随机顺序和各自的反序调用，每次核对列集。"
             "计时包括生成所需训练矩阵和选列，排除列集核对。"
             "每组每种方法取十二次的中位数，再按表中范围求和。分组可以重叠。", "",
             "禁用评估设一个不可达的工作量门槛，保留 V15 换列并补回全部纯删除列。"
             "无成本门槛只要求有足够的复核训练行。各差额均为 V16 减对应对照，负数表示更快。", ""]
    subsets = [("全部",cases), ("无缩宽提案",cases[cases.offered.eq(0)]),
               ("跳过评估",cases[cases.offered.gt(0) & cases.checked.eq(0)]),
               ("启动评估",cases[cases.checked.eq(1)]),
               ("评估后恢复全部",cases[cases.checked.eq(1) & cases.deleted.eq(0)]),
               ("部分恢复",cases[cases.deleted.gt(0) & cases.deleted.lt(cases.offered)]),
               ("保留全部删除",cases[cases.deleted.gt(0) & cases.deleted.eq(cases.offered)]),
               ("超过 2,048 列",cases[cases.p.gt(2048)]),
               ("至少 5,000 行",cases[cases.n_train.ge(5000)])]
    table(lines, ["范围","组数","V8 ms","V15 ms","V16 ms","禁用评估 ms","无成本门槛 ms",
                  "较 V8 ms","较 V15 ms","较禁用评估 ms","较无成本门槛 ms"], (
        [title,len(g),*(f"{g[a].sum():.3f}" for a in OPS),
         *(f"{(g.v16-g[a]).sum():+.3f}" for a in ("v8","v15","skip","forced"))]
        for title,g in subsets if len(g)))
    lines.extend(["## 逐组的选列时间差", ""])
    table(lines, ["范围","对照","组数","中位数 μs","第 10 百分位 μs","第 90 百分位 μs","V16 较快"], (
        [title,name,len(g),*(f"{d.quantile(t):+.2f}" for t in (.50,.10,.90)),d.lt(0).sum()]
        for title,g in subsets if len(g)
        for a,name in (("v8","V8"), ("v15","V15"), ("skip","禁用评估"), ("forced","无成本门槛"))
        for d in [(g.v16-g[a])*1000]))
    lines.extend(["[每组中位数](selection.csv) · [逐次计时](selection.csv.gz)", ""])
    raw.to_csv(folder/"selection.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    cases.to_csv(folder/"selection.csv")
    (folder/"selection.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Verified {len(raw)} individual selector calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
