"""Isolated selector timing with randomized forward/backward blocks."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.joint_peer.selector import select_v14
from research.joint_peer.benchmark import panels, registry
from research.joint_peer.report import load_arms, table
from research.press_peer.selector import select_v13


OPS = dict(v8=select_v8, v13=select_v13, exhaustive=partial(select_v14, prune=False), v14=select_v14)
BLOCKS = 6


def measure(arms):
    v = arms["v14"]
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        target = {}
        for name, op in OPS.items():
            cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
            arm = "v14" if name == "exhaustive" else name
            if panels.bench.digest(cols) != arms[arm].at[i, "cols_sha"]:
                raise ValueError(f"Different selection at {i}, {name}")
            target[name] = cols
        rng = np.random.default_rng([887388, i])
        for block in range(BLOCKS):
            forward = list(rng.permutation(list(OPS)))
            for position, name in enumerate(forward+forward[::-1]):
                op = OPS[name]
                start = perf_counter_ns()
                cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
                elapsed = perf_counter_ns() - start
                if elapsed<=0 or not np.array_equal(cols, target[name]):
                    raise ValueError(f"Timing check failed at {i}, {name}")
                yield dict(case_id=i, method=name, block=block, position=position, elapsed_ns=elapsed)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    v = arms["v14"]
    with threadpool_limits(1):
        raw = pd.DataFrame(measure(arms))
    pairs = raw.groupby(["case_id", "method"])
    if (len(raw)!=len(v)*2*BLOCKS*len(OPS) or not pairs.size().eq(2*BLOCKS).all()
            or raw.duplicated(["case_id", "block", "position"]).any()):
        raise ValueError("Incomplete paired timing")
    cases = v[["dataset","p","k","n_train","base_swaps","proposed","expanded","pruned","accepted"]].join(
        pairs.elapsed_ns.median().unstack()/1e6)
    if cases.isna().any().any():
        raise ValueError("Missing times")
    lines = ["# V14 选列时间复测", "",
             "与正式两轮分开进行，不训练预测器。每个配置预热四种方法，按六个独立随机次序以及各自的反序计时。"
             "每种方法共 12 次。计时包括生成选列所用的训练矩阵和选择器调用，排除列集核验。"
             "逐次核对列号，先取每个配置的中位数。合计估算每个配置执行一次所需的毫秒数，"
             "差额为 V14 减对照后按配置取中位数，单位为微秒。各行范围可重叠。", ""]
    lines.extend(["穷举保留原有联合目标，在最后一步枚举全部子集。"
                  "两者逐组核对选列相同。选列增量包含构造提案和复核的所有差异。"
                  "只有存在提案的配置才运行子集求解器。", ""])
    table(lines, ["范围", "组数", "V8 ms", "V13 ms", "V14 穷举 ms", "V14 ms",
                  "相对 V8 μs", "相对 V13 μs", "相对穷举 μs", "总计相对 V8 ms"], (
        [title, len(g), *(f"{g[a].sum():.3f}" for a in OPS),
         *(f"{(g.v14-g[a]).median()*1000:+.2f}" for a in ("v8","v13","exhaustive")),
         f"{(g.v14-g.v8).sum():+.3f}"]
        for title, g in (("全部", cases), ("未启动扩展", cases[cases.expanded.eq(0)]),
                         ("启动扩展", cases[cases.expanded.eq(1)]),
                         ("扩展后未换列", cases[cases.expanded.eq(1) & cases.accepted.eq(0)]),
                         ("扩展后无提案", cases[cases.expanded.eq(1) & cases.proposed.eq(0)]),
                         ("有提案", cases[cases.proposed.gt(0)]),
                         ("多对提案", cases[cases.proposed.gt(1)]),
                         ("有提案且换列", cases[cases.accepted.gt(0)]),
                         ("超过 2,048 列", cases[cases.p.gt(2048)]),
                         ("至少 5,000 行", cases[cases.n_train.ge(5000)])) if len(g)))
    lines.extend(["[每组中位数](selection.csv) · [逐次计时](selection.csv.gz)", ""])
    raw.to_csv(folder/"selection.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    cases.to_csv(folder/"selection.csv")
    (folder/"selection.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Verified {len(raw)} individual selector calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
