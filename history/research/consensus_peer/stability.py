"""V9 sensitivity to the selector seed at fixed V8 inputs and prediction seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.report import COUNTS, EPS, load_arms, path_name, table, validate_counts, wtl
from research.crossfit_peer import stability as previous
from research.fused_peer.selector import select_v4
from research.residual_peer.stability import SEEDS, panels, registry


ARCHIVE = Path(previous.__file__).parent / "evidence"
LABELS = {**previous.LABELS, "v8": "V8"}


def reference(ref):
    """Only use archived scores under the same input, task and model seed."""
    keys = ["case_id", "seed"]
    # The registered dataset named "null" must remain a string.
    old = pd.read_csv(ARCHIVE / "stability.csv", keep_default_na=False, na_values=[""],
                      float_precision="round_trip").set_index(keys).sort_index()
    expected = pd.MultiIndex.from_product([ref.index, SEEDS])
    if len(ref) != 332 or len(SEEDS) != 8 or not old.index.equals(expected):
        raise ValueError("Expected the same 332 inputs and eight selector seeds per input")
    identity = ["panel", "cohort", "dataset", "metric", "task", "p", "seed", *panels.HASHES]
    past = previous.load_arms(ARCHIVE / "paired.csv")["v4"].loc[ref.index, identity]
    if not past.equals(ref[identity]):
        raise ValueError("V8 and V9 use different inputs, prediction seeds or metrics")
    return old


def trials(ref, old):
    from research.consensus_peer.selector import select_v9

    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired input at {i}")
        x, cache = case.selection_X(), {}

        def evaluate(cols):
            key = panels.bench.digest(cols)
            if key not in cache:
                cache[key] = float(case.score(*case.predict(cols)))
            return cache[key]

        for seed in SEEDS:
            archived = old.loc[(i, seed)]
            cols, info = select_v9(x, case.y, task=case.task, seed=seed)
            if (len(cols) != archived.k or not np.array_equal(cols, np.unique(cols))
                    or cols[0] < 0 or cols[-1] >= row.p):
                raise ValueError(f"Invalid support at {i}, {seed}")
            key = panels.bench.digest(cols)
            hashes = {b: archived["cols_" + b] for b in LABELS}
            scores = {h: archived["score_" + b] for b, h in hashes.items()}
            # All controls were identical on some inputs. Those scores were
            # not materialized by V8 and a new support needs an actual reference.
            if key not in scores and len(scores) == 1 and pd.isna(scores[archived.cols_v4]):
                base = select_v4(x, case.y, task=case.task, seed=seed)[0]
                if panels.bench.digest(base) != archived.cols_v4:
                    raise ValueError(f"Changed V4 reference at {i}, {seed}")
                scores[archived.cols_v4] = evaluate(base)
            if key not in scores:
                scores[key] = evaluate(cols)
            if len(scores) > 1 and not all(np.isfinite(v) for v in scores.values()):
                raise ValueError(f"Missing score for a changed support at {i}, {seed}")
            result = dict(case_id=i, seed=seed, cols_v9=key, score_v9=scores[key],
                          **{field: info[field] for field in COUNTS})
            for name, other in hashes.items():
                result["score_" + name] = scores[other]
                result["v9_vs_" + name] = 0. if other == key else scores[key] - scores[other]
            yield result
        if ix % 50 == 0:
            print(f"{ix}/{len(ref)} distinct inputs", flush=True)


def verify(frame, old):
    output = frame.set_index(["case_id", "seed"]).sort_index()
    if not output.index.equals(old.index):
        raise ValueError("Unexpected V9 input or seed coverage")
    scores = ["score_" + name for name in LABELS]
    for field in scores:
        present = old[field].notna()
        if not old.loc[present, field].equals(output.loc[present, field]):
            raise ValueError(f"Archived scores changed for {field}")
    df = old.drop(columns=scores).join(output, validate="one_to_one").reset_index()
    validate_counts(df, df.cols_v4, df.cols_unadjusted, df.cols_v9)
    return df


def describe(frame):
    lines = ["# V9 选列种子的敏感性", "",
             f"按训练特征、训练目标、测试特征和测试目标的哈希去重，每份输入取最小配置编号，"
             f"共 {frame.case_id.nunique()} 份。选列种子从 {SEEDS.start} 至 {SEEDS.stop-1}，"
             "划分、预测模型、模型种子和指标保持固定。V9 逐次重算列集，核对列数和换列记录。"
             "对照数据复用 V8 的复测记录，相同列集复用已有得分。若四个旧对照全部相同且 V9 换列，重新生成并核对 V4 列集，补算对照得分。所有新列集均重新拟合预测。"
             "若五种方法均选出相同列集，得分差记零，绝对得分留空。", "",
             "不同种子共用测试集。复测不计时，也不增加独立数据集数量。得分差为 V9 减对照，"
             "绝对值不超过 10⁻¹² 计平。输入均值先在同一份输入上平均八次差值，再统计胜平负。", ""]
    rows = []
    for label, g in [("全部", frame), ("主实验", frame[frame.panel.eq("main")]),
                     ("补充实验", frame[frame.panel.ne("main")]), ("光谱", frame[frame.cohort.eq("spectra")]),
                     ("超过 2,048 列", frame[frame.p.gt(2048)])]:
        for name, title in LABELS.items():
            d = g["v9_vs_" + name]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            rows.append([label, title, len(means), len(d), g.cols_v9.ne(g["cols_" + name]).sum(),
                         wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}", wtl(means),
                         f"{(wins >= 6).sum()} / {(losses >= 6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "增 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## V9 相对 V4 的换列", "",
                  "按是否探测前八列、是否形成自适应组合及是否换列分组。同一输入在不同种子下可能进入不同组。"
                  "未形成组合时已核对列集与 V6 一致。代表列和换入列分别累计。", ""])
    table(lines, ["范围", "路径", "换列", "输入", "次数", "代表列", "换入列", "对 V6 胜 / 平 / 负",
                  "对 V4 胜 / 平 / 负", "对 V7 胜 / 平 / 负", "对 V8 胜 / 平 / 负"], (
        [title, path_name(probed, adaptive), "是" if changed else "否", g.case_id.nunique(), len(g),
         g.anchors.sum(), g.exchanged.sum(),
         *(wtl(g["v9_vs_" + name]) for name in LABELS)]
        for title, sub in (("全部", frame), ("超过 2,048 列", frame[frame.p.gt(2048)]))
        for (probed, adaptive, changed), g in sub.groupby([sub.probed, sub.adaptive, sub.exchanged.gt(0)])))
    lines.extend(["## 至少一次列集不同的数据集", "",
                  "按数据集与指标汇总全部选列种子，包含同列集的零差值。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "对 V6 胜 / 平 / 负", "平均差",
                  "对 V4 胜 / 平 / 负", "平均差", "对 V7 胜 / 平 / 负", "平均差", "对 V8 胜 / 平 / 负", "平均差"], (
        [name, metric, g.case_id.nunique(), len(g),
         *(v for b in LABELS for d in [g["v9_vs_" + b]] for v in (wtl(d), f"{d.mean():+.6f}"))]
        for (name, metric), g in frame.groupby(["dataset", "metric"])
        if any(g.cols_v9.ne(g["cols_" + b]).any() for b in LABELS)))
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
