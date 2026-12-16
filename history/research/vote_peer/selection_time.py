"""Separate paired timing check of V12's incremental selection cost, with no model fits."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.substitute_peer.selector import select_v11
from research.vote_peer.benchmark import panels, registry
from research.vote_peer.report import load_arms, table
from research.vote_peer.selector import select_v12


BLOCKS = 10


def measure(arms):
    v = arms["v12"]
    for case, i, panel in registry.inputs(set(v.index)):
        row = v.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Changed input at {i}")
        ops = (select_v11, select_v12)
        expected = []
        for name, op in zip(("v11", "v12"), ops):
            cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
            if panels.bench.digest(cols) != arms[name].at[i, "cols_sha"]:
                raise ValueError(f"Unexpected support for {name} at {i}")
            expected.append(cols)
        for block in range(BLOCKS):
            schedule = (0, 1, 1, 0) if (i+block) % 2 else (1, 0, 0, 1)
            for pos, idx in enumerate(schedule):
                op = ops[idx]
                start = perf_counter_ns()
                cols, _ = op(case.selection_X(), case.y, task=case.task, seed=case.seed)
                elapsed = perf_counter_ns() - start
                if elapsed <= 0 or not np.array_equal(cols, expected[idx]):
                    raise ValueError(f"Unstable selection at {i}")
                yield dict(case_id=i, block=block, position=pos, method=("v11", "v12")[idx],
                           elapsed_ns=elapsed)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    v = arms["v12"]
    with threadpool_limits(1):
        raw = pd.DataFrame(measure(arms))
    pairs = raw.groupby(["case_id", "method"])
    if (len(raw) != len(v)*4*BLOCKS or not pairs.size().eq(2*BLOCKS).all()
            or raw.duplicated(["case_id", "block", "position"]).any()):
        raise ValueError("Incomplete timing check")
    med = pairs.elapsed_ns.median().unstack() / 1e6
    cases = v[["dataset", "p", "k", "attempted", "replaced", "exchanged"]].join(med)
    cases["diff_ms"] = cases.v12-cases.v11
    cases["ratio"] = cases.v12/cases.v11
    if not np.isfinite(cases.ratio).all():
        raise ValueError("Missing or invalid selected times")
    lines = ["# 新增检查的选列成本", "",
             "独立于正式计时。426 个配置均按原输入预热两种选择器，逐次核对列号。"
             "每个配置交替使用 V11、V12、V12、V11 及反序，共十个四次调用的区块，每种方法计时 20 次。"
             "计时包含生成选列所用的训练矩阵和选择器调用，排除列集核验及最终模型。"
             "先对每组每种方法取中位数，再汇总。微秒差和时间比均按配置取中位数。合计相当于每组调用一次。"
             "高维与其他行有重叠。此表不参与正式的三项达标统计。", ""]
    table(lines, ["范围", "配置", "V11 合计 ms", "V12 合计 ms", "差额合计 ms", "逐组差额 μs", "V12 / V11"], (
        [label, len(g), f"{g.v11.sum():.3f}", f"{g.v12.sum():.3f}", f"{g.diff_ms.sum():+.3f}",
         f"{g.diff_ms.median()*1000:+.2f}", f"{g.ratio.median():.4f}"]
        for label, g in (("全部", cases), ("未尝试", cases[cases.attempted.eq(0)]),
                         ("尝试替代", cases[cases.attempted.eq(1)]),
                         ("启用且未换列", cases[cases.replaced.eq(1) & cases.exchanged.eq(0)]),
                         ("启用且换列", cases[cases.replaced.eq(1) & cases.exchanged.gt(0)]),
                         ("超过 2,048 列", cases[cases.p.gt(2048)])) if len(g)))
    lines.extend(["[逐配置耗时](selection.csv) · [原始计时](selection.csv.gz)", ""])
    raw.to_csv(folder/"selection.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    cases.to_csv(folder/"selection.csv")
    (folder/"selection.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Verified {len(raw)} individual selection calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
