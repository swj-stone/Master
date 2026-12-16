"""V12 on the same distinct inputs, selector seeds and fixed model seeds as V11."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.substitute_peer import stability as previous
from research.fused_peer.selector import select_v4
from research.vote_peer.report import (
    ARCHIVE, COUNTS, EPS, load_arms, path_name, table, validate_counts, wtl,
)
from research.residual_peer.stability import SEEDS, panels, registry


LABELS = {**previous.LABELS, "v11": "V11"}
INDEX = previous.INDEX


def reference(ref):
    # Preserve the dataset called "null". Blank scores denote identical supports.
    old = pd.read_csv(ARCHIVE / "stability.csv", keep_default_na=False, na_values=[""],
                      float_precision="round_trip").set_index(INDEX).sort_index()
    expected = pd.MultiIndex.from_product([ref.index, SEEDS])
    if len(ref) != 332 or len(SEEDS) != 8 or not old.index.equals(expected):
        raise ValueError("Expected the same 332 inputs and eight selector seeds per input")
    metadata = ["panel", "cohort", "dataset", "metric", "task", "p", "n_train"]
    identity = [*metadata, "seed", *panels.HASHES]
    past = previous.load_arms(ARCHIVE / "paired.csv")["v4"].loc[ref.index, identity]
    aligned = ref.loc[old.index.get_level_values("case_id"), metadata]
    if (not past.equals(ref[identity])
            or not old[metadata].reset_index(drop=True).equals(aligned.reset_index(drop=True))):
        raise ValueError("V11 and V12 have different inputs, prediction seeds or metrics")
    # V8 used "checked" for its validation count. Keep the two definitions distinct.
    archive_fields = {key: key+"_v11" for key in previous.COUNTS}
    return old.rename(columns={**archive_fields, "checked": "checked_v8"})


def score_record(case, x, archived, cols, seed, cache):
    """Materialize the old reference only if a different support needs comparison."""
    hashes = {b: archived["cols_" + b] for b in LABELS}
    key = panels.bench.digest(cols)
    for name, digest in hashes.items():
        value = archived["score_" + name]
        if pd.isna(value):
            continue
        if not np.isfinite(value) or value != cache.setdefault(digest, value):
            raise ValueError(f"Inconsistent {name} score for {case.key} and {seed}")
    unique = set(hashes.values())
    if unique - cache.keys():
        if len(unique) > 1:
            raise ValueError(f"Missing score for different archived supports at {case.key}, {seed}")
        if key not in unique:
            base = select_v4(x, case.y, task=case.task, seed=seed)[0]
            if panels.bench.digest(base) != archived.cols_v4:
                raise ValueError(f"Changed V4 support at {case.key}, {seed}")
            cache[archived.cols_v4] = float(case.score(*case.predict(base)))
    if key not in unique and key not in cache:
        cache[key] = float(case.score(*case.predict(cols)))
    if len(unique | {key}) > 1 and not all(np.isfinite(cache[h]) for h in unique | {key}):
        raise ValueError(f"Nonfinite score at {case.key}, {seed}")
    result = dict(cols_v12=key, score_v12=cache.get(key, np.nan))
    for name, other in hashes.items():
        result["score_" + name] = cache.get(other, np.nan)
        result["v12_vs_" + name] = 0. if other == key else cache[key] - cache[other]
    return result


def trials(ref, old):
    from research.vote_peer.selector import select_v12

    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired input at {i}")
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            archived = old.loc[(i, seed)]
            cols, info = select_v12(x, case.y, task=case.task, seed=seed)
            if (len(cols) != archived.k or not np.array_equal(cols, np.unique(cols))
                    or cols[0] < 0 or cols[-1] >= row.p):
                raise ValueError(f"Invalid support at {i}, {seed}")
            yield dict(case_id=i, seed=seed, **{field: info[field] for field in COUNTS},
                       **score_record(case, x, archived, cols, seed, cache))
        if ix % 50 == 0:
            print(f"{ix}/{len(ref)} distinct inputs", flush=True)


def verify(frame, old):
    output = frame.set_index(INDEX).sort_index()
    if not output.index.equals(old.index):
        raise ValueError("Unexpected V12 input or seed coverage")
    scores = ["score_" + name for name in LABELS]
    for field in scores:
        present = old[field].notna()
        if not old.loc[present, field].equals(output.loc[present, field]):
            raise ValueError(f"Archived scores changed for {field}")
    df = old.drop(columns=scores).join(output, validate="one_to_one").reset_index()
    validate_counts(df, df.cols_v4, df.cols_unadjusted, df.cols_v12, df.cols_v11,
                    df.adaptive_v11, df.screened_v11)
    return df


def describe(frame):
    lines = ["# V12 对选列种子的敏感性", "",
             f"按训练特征、训练目标、测试特征和测试目标哈希去重，保留最小配置编号，共 {frame.case_id.nunique()} 份输入。"
             f"每份输入仅改变选列种子，从 {SEEDS.start} 至 {SEEDS.stop-1}，划分、预测模型、模型种子和指标固定。"
             "V12 每次重新选列并核对 K。对照沿用 V11 的复测记录，同一输入与列集的预测得分只需计算一次。"
             "新出现的列集重新训练预测。若对照全部相同且缺少绝对得分，在 V12 选择不同列集时重建 V4 补算。"
             "所有方法列集相同时得分差记零，未计算的绝对得分留空。", "",
             "复测不计时。种子共用测试集，不能视作新增的独立数据。"
             "得分差为 V12 减对照，绝对值至多 10⁻¹² 计平。输入均值先在同一份输入上平均八次差，再统计胜平负。", ""]
    rows = []
    for label, g in (("全部", frame), ("主实验", frame[frame.panel.eq("main")]),
                     ("补充实验", frame[frame.panel.ne("main")]), ("光谱", frame[frame.cohort.eq("spectra")]),
                     ("超过 2,048 列", frame[frame.p.gt(2048)]),
                     ("训练行数至少 5,000", frame[frame.n_train.ge(5000)])):
        for name, title in LABELS.items():
            d = g["v12_vs_" + name]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            rows.append([label, title, len(means), len(d), g.cols_v12.ne(g["cols_" + name]).sum(),
                         wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}", wtl(means),
                         f"{(wins >= 6).sum()} / {(losses >= 6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "增 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 完整列集检查及列集变化", "",
                  "同一输入在不同选列种子下可能进入不同组。未启用替代路径时逐组核对与 V11 的列集。"
                  "检查与跳过按不同换入候选计数，换入列数相对 V4 初选计算。", ""])
    frame = frame.assign(changed=frame.cols_v12.ne(frame.cols_v11))
    table(lines, ["范围", "路径", "与 V11 列集不同", "输入", "次数", "检查", "跳过", "换入列",
                  *(f"对 {title} 胜 / 平 / 负" for title in LABELS.values())], (
        [title, path_name(*route), "是" if changed else "否", g.case_id.nunique(), len(g),
         g.checked.sum(), g.blocked.sum(), g.exchanged.sum(), *(wtl(g["v12_vs_" + name]) for name in LABELS)]
        for title, sub in (("全部", frame), ("超过 2,048 列", frame[frame.p.gt(2048)]),
                           ("训练行数至少 5,000", frame[frame.n_train.ge(5000)]))
        for (*route, changed), g in sub.groupby(["probed", "adaptive", "attempted", "replaced", "changed"])))
    lines.extend(["## 至少一次列集不同的数据集", "",
                  "按数据集与指标汇总全部选列种子，包含相同列集的零差值。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "尝试", "启用", "与 V11 列集不同",
                  *(v for title in LABELS.values() for v in (f"对 {title} 胜 / 平 / 负", "平均差"))], (
        [name, metric, g.case_id.nunique(), len(g), g.attempted.sum(), g.replaced.sum(), g.changed.sum(),
         *(v for b in LABELS for d in [g["v12_vs_" + b]] for v in (wtl(d), f"{d.mean():+.6f}"))]
        for (name, metric), g in frame.groupby(["dataset", "metric"])
        if any(g.cols_v12.ne(g["cols_" + b]).any() for b in LABELS)))
    lines.extend(["[逐输入、逐种子的列集哈希和得分差](stability.csv)", ""])
    return "\n".join(lines)


def run(folder):
    ref = load_arms(folder / "paired.csv")["v4"].drop_duplicates(list(panels.HASHES))
    old = reference(ref)
    with threadpool_limits(1):
        df = verify(pd.DataFrame(trials(ref, old)), old)
    df.to_csv(folder / "stability.csv", index=False)
    (folder / "stability.md").write_text(describe(df), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
