"""Keep the data, model and scoring fixed while changing only the V14 selection seed."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.press_peer import stability as previous
from research.press_peer.report import EPS, table, wtl
from research.residual_peer.stability import SEEDS, panels, registry


ARCHIVE = Path(previous.__file__).parent / "evidence"
INDEX = previous.INDEX
LABELS = {"v8": "V8", "v13": "V13", **previous.LABELS}
CORE = ("v8", "v13", "v12", "unadjusted")


def reference(ref):
    """Preserve the named dataset 'null' and missing scores for identical selections."""
    path = ARCHIVE / "stability.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != (
            "2683733d0b571214a05199052e170ffc8d7439b3159807c8130af5a931a99e7e"):
        raise ValueError("Changed V13 stability archive")
    old = pd.read_csv(path, keep_default_na=False, na_values=[""],
                      float_precision="round_trip").set_index(INDEX).sort_index()
    if len(ref) != 332 or len(SEEDS) != 8 or not old.index.equals(pd.MultiIndex.from_product([ref.index, SEEDS])):
        raise ValueError("Expected 332 paired inputs and eight selection seeds per input")
    meta = ["panel", "cohort", "dataset", "metric", "task", "p", "n_train"]
    aligned = ref.loc[old.index.get_level_values("case_id"), meta].reset_index(drop=True)
    if not old[meta].reset_index(drop=True).equals(aligned):
        raise ValueError("Unpaired V13 stability panel")
    return old.rename(columns={name: name+"_v13" for name in (*previous.COUNTS, "route")})


def compare(case, x, archived, cols, seed, cache):
    """Cache model scores only within an input, indexed by the selected column array."""
    key = panels.bench.digest(cols)
    hashes = {name: archived["cols_"+name] for name in LABELS}
    for name, h in hashes.items():
        score = archived["score_"+name]
        if pd.notna(score) and (not np.isfinite(score) or score != cache.setdefault(h, score)):
            raise ValueError(f"Inconsistent archived score at {case.key}, {seed}, {name}")
    # A blank V13 row meant that every selector chose the same support. Refit
    # that support only if V14 differs. Never treat missing scores as zeros.
    if set(hashes.values()) - cache.keys():
        if len(set(hashes.values())) != 1:
            raise ValueError(f"Missing score for distinct controls at {case.key}, {seed}")
        if key != archived.cols_v8:
            base = select_v8(x, case.y, task=case.task, seed=seed)[0]
            if panels.bench.digest(base) != archived.cols_v8:
                raise ValueError(f"Changed V8 support at {case.key}, {seed}")
            cache[archived.cols_v8] = float(case.score(*case.predict(base)))
    if key != archived.cols_v8 and key not in cache:
        cache[key] = float(case.score(*case.predict(cols)))
    result = dict(cols_v14=key, score_v14=cache.get(key, np.nan))
    for name, h in hashes.items():
        diff = 0. if key == h else cache[key] - cache[h]
        if not np.isfinite(diff):
            raise ValueError(f"Nonfinite score at {case.key}, {seed}")
        result["score_"+name] = cache.get(h, np.nan)
        result["v14_vs_"+name] = diff
    return result


def trials(ref, old):
    from research.joint_peer.selector import COUNTERS, select_v14

    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired data at {i}")
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            archived = old.loc[(i, seed)]
            cols, info = select_v14(x, case.y, task=case.task, seed=seed)
            if (len(cols) != archived.k or not np.array_equal(cols, np.unique(cols))
                    or cols[0] < 0 or cols[-1] >= row.p):
                raise ValueError(f"Invalid support at {i}, {seed}")
            result = compare(case, x, archived, cols, seed, cache)
            if (info["base_swaps"] != archived.accepted_v8
                    or (info["accepted"] > 0) != (result["cols_v14"] != archived.cols_v8)
                    or not 0 <= info["accepted"] <= info["proposed"] <= 8*info["expanded"] <= 8):
                raise ValueError(f"V8 and V14 counters disagree at {i}, {seed}")
            yield dict(case_id=i, seed=seed, **{f: info[f] for f in COUNTERS}, **result)
        if ix % 50 == 0:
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
    return old.drop(columns=scores).join(new, validate="one_to_one").reset_index()


def describe(frame):
    lines = ["# V14 选列种子复测", "",
             f"按训练和测试特征及目标的哈希去重，保留最小配置编号，共 {frame.case_id.nunique()} 份输入。"
             f"每份固定划分、预测模型、模型种子和指标，用 {SEEDS.start} 至 {SEEDS.stop-1} 八个选列种子复测。"
             "V14 每次重选并核对列数，历史方法用 V13 归档。相同输入、相同列集复用得分。"
             "新列集重新拟合，若所有方法列集相同，未计算的绝对得分留空，差值记零。", "",
             "复测不计时，多次使用同一测试集。胜平负按 V14 减对照的测试得分差统计，绝对值至多 10⁻¹² 计平。"
             "输入均值先在每份输入上平均八次得分差。各分组可重叠。", ""]
    rows = []
    for label, g in (("全部", frame), ("原实验", frame[frame.panel.eq("main")]),
                     ("补充", frame[frame.panel.ne("main")]), ("光谱", frame[frame.cohort.eq("spectra")]),
                     ("至少 1,024 列", frame[frame.p.ge(1024)]), ("超过 2,048 列", frame[frame.p.gt(2048)]),
                     ("训练行数至少 5,000", frame[frame.n_train.ge(5000)])):
        for name in LABELS if label == "全部" else CORE:
            d = g["v14_vs_"+name]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            rows.append([label, LABELS[name], len(means), len(g), g.cols_v14.ne(g["cols_"+name]).sum(),
                         wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}", wtl(means),
                         f"{(wins >= 6).sum()} / {(losses >= 6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "增 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 至少一次与 V8 列集不同的数据集", "",
                  "按数据集与指标汇总全部复测，包含相同列集的零差值。提案和接受数按列对求和。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "提案", "接受", "与 V8 列集不同",
                  "对 V8 胜 / 平 / 负", "平均差", "对 V13 胜 / 平 / 负", "平均差"], (
        [name, metric, g.case_id.nunique(), len(g), g.proposed.sum(), g.accepted.sum(),
         g.cols_v14.ne(g.cols_v8).sum(), wtl(g.v14_vs_v8), f"{g.v14_vs_v8.mean():+.6f}",
         wtl(g.v14_vs_v13), f"{g.v14_vs_v13.mean():+.6f}"]
        for (name, metric), g in frame.groupby(["dataset", "metric"]) if g.cols_v14.ne(g.cols_v8).any()))
    lines.extend(["[逐输入与种子结果](stability.csv)", ""])
    return "\n".join(lines)


def run(folder):
    from research.joint_peer.report import load_arms

    # load_arms verifies input hashes, model seeds and controls against V13.
    ref = load_arms(folder / "paired.csv")["v4"].sort_index().drop_duplicates(list(panels.HASHES))
    old = reference(ref)
    with threadpool_limits(1):
        data = verify(pd.DataFrame(trials(ref, old)), old)
    data.to_csv(folder / "stability.csv", index=False)
    (folder / "stability.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} paired selector seed trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
