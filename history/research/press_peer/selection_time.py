"""Isolated selector timing with randomized forward/backward blocks."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.vote_peer.selector import select_v12
from research.press_peer.benchmark import panels, registry
from research.press_peer.report import load_arms, table
from research.press_peer.selector import select_v13


OPS = dict(v8=select_v8, v12=select_v12, no_wide=partial(select_v13, wide=0), v13=select_v13)
BLOCKS = 6


def measure(arms):
    v = arms["v13"]
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        target = {}
        for name, op in OPS.items():
            cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
            arm = ("v4" if row.generated else "v13") if name=="no_wide" else name
            if panels.bench.digest(cols) != arms[arm].at[i, "cols_sha"]:
                raise ValueError(f"Different selection at {i}, {name}")
            target[name] = cols
        rng = np.random.default_rng([885288, i])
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
    v = arms["v13"]
    with threadpool_limits(1):
        raw = pd.DataFrame(measure(arms))
    pairs = raw.groupby(["case_id", "method"])
    if (len(raw)!=len(v)*2*BLOCKS*len(OPS) or not pairs.size().eq(2*BLOCKS).all()
            or raw.duplicated(["case_id", "block", "position"]).any()):
        raise ValueError("Incomplete paired timing")
    cases = v[["dataset","p","k","base_swaps","proposed","wide","generated","accepted","fresh"]].join(
        pairs.elapsed_ns.median().unstack()/1e6)
    if cases.isna().any().any():
        raise ValueError("Missing times")
    lines = ["# V13 选列时间复测", "",
             "与正式两轮分开进行，不训练预测器。每个配置预热四种方法，按六个独立随机次序以及各自的反序计时。"
             "每种方法共 12 次。计时包括生成选列所用的训练矩阵和选择器调用，排除列集核验。"
             "逐次核对列号，先取每个配置的中位数。合计估算每个配置执行一次所需的毫秒数，"
             "差额为 V13 减对照后按配置取中位数，单位为微秒。各行范围可重叠。", ""]
    table(lines, ["范围", "配置", "V8 ms", "V12 ms", "关闭高维扩展 ms", "V13 ms",
                  "相对 V8 μs", "相对 V12 μs", "扩展增量 μs"], (
        [title, len(g), *(f"{g[a].sum():.3f}" for a in OPS),
         *(f"{(g.v13-g[a]).median()*1000:+.2f}" for a in ("v8","v12","no_wide"))]
        for title, g in (("全部", cases), ("V12 提案", cases[cases.base_swaps.gt(0)]),
                         ("未触发", cases[cases.base_swaps.eq(0) & cases.wide.eq(0)]),
                         ("启动高维搜索", cases[cases.wide.eq(1)]),
                         ("新增但未通过", cases[cases.generated.gt(0) & cases.accepted.eq(0)]),
                         ("通过新增候选", cases[cases.generated.gt(0) & cases.accepted.gt(0)]),
                         ("超过 2,048 列", cases[cases.p.gt(2048)])) if len(g)))
    lines.extend(["[每组中位数](selection.csv) · [逐次计时](selection.csv.gz)", ""])
    raw.to_csv(folder/"selection.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    cases.to_csv(folder/"selection.csv")
    (folder/"selection.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Verified {len(raw)} individual selector calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
