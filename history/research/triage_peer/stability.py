"""V15 sensitivity to selector seeds, keeping the data and model seeds fixed."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.joint_peer import stability as previous
from research.joint_peer.selector import COUNTERS as PREVIOUS_COUNTERS
from research.press_peer.report import EPS, table, wtl
from research.residual_peer.stability import SEEDS, panels, registry


ARCHIVE = Path(previous.__file__).parent / "evidence"
INDEX = previous.INDEX
LABELS = {"v14": "V14", **previous.LABELS}
CORE = ("v8", "v14", "v13", "unadjusted")


def reference(ref):
    path = ARCHIVE/"stability.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()!=(
            "2691cb6f42327e51b52ec4803d3974cda01743a053d861a60dfddac31c1272c8"):
        raise ValueError("Changed V14 stability archive")
    # The data include a dataset literally named 'null'. Blank scores are missing.
    old = pd.read_csv(path, keep_default_na=False, na_values=[""],
                      float_precision="round_trip").set_index(INDEX).sort_index()
    expected = pd.MultiIndex.from_product([ref.index, SEEDS])
    if len(ref)!=332 or len(SEEDS)!=8 or not old.index.equals(expected):
        raise ValueError("Expected 332 paired inputs and eight selection seeds per input")
    meta = ["panel", "cohort", "dataset", "metric", "task", "p", "n_train"]
    aligned = ref.loc[old.index.get_level_values("case_id"), meta].reset_index(drop=True)
    if not old[meta].reset_index(drop=True).equals(aligned):
        raise ValueError("Unpaired V14 stability panel")
    return old.rename(columns={name: name+"_v14" for name in PREVIOUS_COUNTERS})


def compare(case, x, prior, seed, cols, info, cache):
    digest = panels.bench.digest
    key = digest(cols)
    hashes = {name: prior["cols_"+name] for name in LABELS}
    for name, h in hashes.items():
        score = prior["score_"+name]
        if pd.notna(score) and (not np.isfinite(score) or score!=cache.setdefault(h, score)):
            raise ValueError(f"Inconsistent archived score at {case.key}, {seed}, {name}")
    # Existing rows without scores are permitted only for entirely identical supports.
    missing = set(hashes.values()) - cache.keys()
    if missing and len(set(hashes.values()))!=1:
        raise ValueError(f"Missing score for distinct controls at {case.key}, {seed}")
    if key!=prior.cols_v8:
        base = select_v8(x, case.y, task=case.task, seed=seed)[0]
        if (digest(base)!=prior.cols_v8 or len(base)!=prior.k or
                len(np.setdiff1d(cols, base, assume_unique=True))!=info["accepted"]):
            raise ValueError(f"Changed V8 support or V15 accounting at {case.key}, {seed}")
        if missing:
            cache[prior.cols_v8] = float(case.score(*case.predict(base)))
        if key not in cache:
            cache[key] = float(case.score(*case.predict(cols)))
    elif info["accepted"] or info["deleted"]:
        raise ValueError(f"Exchange counters inconsistent with identical support at {case.key}, {seed}")
    result = dict(cols_v15=key, score_v15=cache.get(key, np.nan), k_v15=len(cols))
    for name, h in hashes.items():
        diff = 0. if key==h else cache[key]-cache[h]
        if not np.isfinite(diff):
            raise ValueError(f"Nonfinite score at {case.key}, {seed}, {name}")
        result["score_"+name] = cache.get(h, np.nan)
        result["v15_vs_"+name] = diff
    return result


def trials(ref, old):
    from research.triage_peer.selector import COUNTERS, select_v15

    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel!=panel or panels.input_hashes(case)!=tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired data at {i}")
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            prior = old.loc[(i, seed)]
            cols, info = select_v15(x, case.y, task=case.task, seed=seed)
            if (not 0<len(cols)<=prior.k or prior.k-len(cols)!=info["deleted"]
                    or not np.array_equal(cols, np.unique(cols)) or cols[0]<0 or cols[-1]>=row.p):
                raise ValueError(f"Invalid support at {i}, {seed}")
            result = compare(case, x, prior, seed, cols, info, cache)
            yield dict(case_id=i, seed=seed, **{k: info[k] for k in COUNTERS}, **result)
        if ix%50==0:
            print(f"{ix}/{len(ref)} distinct inputs", flush=True)


def verify(data, old):
    new = data.set_index(INDEX).sort_index()
    if not new.index.equals(old.index):
        raise ValueError("Incorrect input and seed coverage")
    scores = ["score_"+name for name in LABELS]
    for field in scores:
        present = old[field].notna()
        if not old.loc[present, field].equals(new.loc[present, field]):
            raise ValueError(f"Changed historical score for {field}")
    joined = old.drop(columns=scores).join(new, validate="one_to_one")
    return joined.copy().reset_index()


def describe(frame):
    lines = ["# V15 选列种子复测", "",
             "按训练和测试特征及目标的哈希去重，保留最小配置编号，共 332 份输入。"
             f"每份用种子 {SEEDS.start} 至 {SEEDS.stop-1} 复测。划分、模型、模型种子、评价指标不变。"
             "对照得分与列集哈希来自 [V14 复测](../../joint_peer/evidence/stability.md)。"
             "V15 改变列集时重建 V8 核对换入数。相同输入和列集复用得分，新列集重新训练。"
             "当所有列集相同时可省略绝对得分，差值记零。", "",
             "本项不计时。逐次胜平负按 V15 减对照的得分计算，绝对差至多 10⁻¹² 计平。"
             "先对每份输入的八个种子求均值，再按输入计算胜平负。最后一列给出至少六次胜出和至少六次落后的输入数。"
             "同一输入反复使用相同的测试集，各分组可重叠。", ""]
    groups = [("全部",frame), ("原实验",frame[frame.panel.eq("main")]),
              ("补充",frame[frame.panel.ne("main")]), ("光谱",frame[frame.cohort.eq("spectra")]),
              ("回归",frame[frame.task.eq("regression")]), ("分类",frame[frame.task.ne("regression")]),
              ("超过 2,048 列",frame[frame.p.gt(2048)]), ("训练行数至少 5,000",frame[frame.n_train.ge(5000)])]
    rows = []
    for label, g in groups:
        for name in LABELS if label=="全部" else CORE:
            d = g["v15_vs_"+name]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            rows.append([label, LABELS[name], len(means), len(g), g.cols_v15.ne(g["cols_"+name]).sum(),
                         wtl(d), f"{(d>=.02-EPS).sum()} / {(d<=-.02+EPS).sum()}", wtl(means),
                         f"{(wins>=6).sum()} / {(losses>=6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "升 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 宽度变化", "",
                  "以 V8 的列数为参照。分组后的比较只统计发生相应操作的次数，不能用于推断操作本身的因果效应。", ""])
    table(lines, ["操作", "次数", "输入", "V8 平均列数", "V15 平均列数", "减少列数合计", "V15 对 V8 胜 / 平 / 负",
                  "V15 对 V14 胜 / 平 / 负"], (
        [label,len(g),g.case_id.nunique(),f"{g.k.mean():.1f}",f"{g.k_v15.mean():.1f}",g.deleted.sum(),
         wtl(g.v15_vs_v8),wtl(g.v15_vs_v14)]
        for label,g in (("全部",frame), ("缩列",frame[frame.deleted.gt(0)]),
                        ("同宽换列",frame[frame.deleted.eq(0) & frame.accepted.gt(0)]),
                        ("与 V8 相同",frame[frame.cols_v15.eq(frame.cols_v8)])) if len(g)))
    lines.extend(["## 至少一次与 V8 列集不同的数据集", "",
                  "按数据集和指标平均所有复测，包含相同列集的零差值。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "缩列次数", "减少列数合计", "与 V8 列集不同",
                  "对 V8 胜 / 平 / 负", "平均差", "对 V14 胜 / 平 / 负", "平均差"], (
        [name,metric,g.case_id.nunique(),len(g),g.deleted.gt(0).sum(),g.deleted.sum(),
         g.cols_v15.ne(g.cols_v8).sum(),wtl(g.v15_vs_v8),f"{g.v15_vs_v8.mean():+.6f}",
         wtl(g.v15_vs_v14),f"{g.v15_vs_v14.mean():+.6f}"]
        for (name,metric), g in frame.groupby(["dataset","metric"]) if g.cols_v15.ne(g.cols_v8).any()))
    lines.extend(["[逐输入与种子结果](stability.csv)", ""])
    return "\n".join(lines)


def run(folder):
    from research.triage_peer.report import load_arms

    ref = load_arms(folder/"paired.csv")["v4"].sort_index().drop_duplicates(list(panels.HASHES))
    old = reference(ref)
    with threadpool_limits(1):
        data = verify(pd.DataFrame(trials(ref, old)), old)
    data.to_csv(folder/"stability.csv", index=False)
    (folder/"stability.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} paired selector seed trials.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
