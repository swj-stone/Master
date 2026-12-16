"""Re-evaluate V8 on the eight V7 stability seeds and the same distinct inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.report import (
    COUNTS, EPS, load_arms, stages, table, validate_counts, validation_outcomes,
)
from research.innovation_peer import stability as previous
from research.residual_peer.stability import SEEDS, panels, registry, wtl


ARCHIVE = Path(previous.__file__).parent / "evidence"
LABELS = {"unadjusted": "V6 未校正", "v4": "V4", "v7": "V7"}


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
        raise ValueError("V7 and V8 use different inputs, prediction seeds or metrics")
    return old


def trials(ref, old):
    from research.crossfit_peer.selector import select_v8

    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Unpaired input at {i}")
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            archived = old.loc[(i, seed)]
            cols, info = select_v8(x, case.y, task=case.task, seed=seed)
            if (len(cols) != archived.k or not np.array_equal(cols, np.unique(cols))
                    or cols[0] < 0 or cols[-1] >= row.p):
                raise ValueError(f"Invalid support at {i}, {seed}")
            key = panels.bench.digest(cols)
            result = dict(case_id=i, seed=seed, n_train=len(case.y), cols_v8=key,
                          **{field: info[field] for field in COUNTS})
            # Fill from an identical archived support, otherwise score V8 once.
            # All archived scores are blank only when every control agrees.
            for name in LABELS:
                if archived["cols_" + name] == key:
                    score = archived["score_" + name]
                    break
            else:
                if key not in cache:
                    cache[key] = float(case.score(*case.predict(cols)))
                score = cache[key]
            result["score_v8"] = score
            for name in LABELS:
                same = key == archived["cols_" + name]
                delta = 0. if same else score - archived["score_" + name]
                if not np.isfinite(delta):
                    raise ValueError(f"Score missing for a changed support at {i}, {seed}")
                result["v8_vs_" + name] = delta
            yield result
        if ix % 50 == 0:
            print(f"{ix}/{len(ref)} distinct inputs", flush=True)


def verify(frame, old):
    output = frame.set_index(["case_id", "seed"]).sort_index()
    if not output.index.equals(old.index):
        raise ValueError("Unexpected V8 input or seed coverage")
    df = old.join(output, validate="one_to_one").reset_index()
    validate_counts(df, df.cols_v4, df.cols_unadjusted, df.cols_v8)
    expected = df.exchanged_unadjusted.where(df.n_train.ge(416), 0)
    if not expected.equals(df.proposed):
        raise ValueError("V8 proposals differ from the V6 exchange counts")
    return df


def describe(frame):
    lines = ["# V8 选列种子的敏感性", "",
             f"按训练特征、训练目标、测试特征和测试目标的哈希去重，每份输入取最小配置编号，"
             f"共 {frame.case_id.nunique()} 份。选列种子从 {SEEDS.start} 至 {SEEDS.stop-1}，"
             "划分、预测模型、模型种子和指标保持固定。V8 逐次重算列集，核对列数和提议数量。"
             "对照数据复用 V7 的种子复测记录。V8 命中相同列集时沿用其得分，新列集重新训练预测。"
             "若四种方法均选出相同列集，得分差记零，绝对得分留空。", "",
             "不同种子共用测试集。复测不计时，也不增加独立数据集数量。得分差为 V8 减对照，"
             "绝对值不超过 10⁻¹² 计平。输入均值先在同一份输入上平均八次差值，再统计胜平负。", ""]
    rows = []
    for label, g in [("全部", frame), ("主实验", frame[frame.panel.eq("main")]),
                     ("补充实验", frame[frame.panel.ne("main")]), ("光谱", frame[frame.cohort.eq("spectra")]),
                     ("超过 2,048 列", frame[frame.p.gt(2048)])]:
        for name, title in LABELS.items():
            d = g["v8_vs_" + name]
            means = d.groupby(g.case_id).mean()
            wins = d.gt(EPS).groupby(g.case_id).sum()
            losses = d.lt(-EPS).groupby(g.case_id).sum()
            rows.append([label, title, len(means), len(d), g.cols_v8.ne(g["cols_" + name]).sum(),
                         wtl(d), f"{(d >= .02-EPS).sum()} / {(d <= -.02+EPS).sum()}", wtl(means),
                         f"{(wins >= 6).sum()} / {(losses >= 6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "增 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 复核和回退", "",
                  "以独立 V6 与 V4 是否选择相同列集判断有无提议。如果列集不同且训练样本少于 416 行，"
                  "V8 跳过生成提议并返回 V4。复核与接受按列对计。每次选列单独计一次，同一输入可跨行出现。", ""])
    rows = []
    for label, mask in stages(frame.exchanged_unadjusted.gt(0), frame.n_train, frame.checked):
        g = frame[mask]
        rows.append([label, g.case_id.nunique(), len(g), g.checked.sum(), g.accepted.sum(),
                     *(wtl(g["v8_vs_" + name]) for name in LABELS)])
    table(lines, ["路径", "输入", "次数", "复核", "接受", "对 V6 胜 / 平 / 负", "对 V4 胜 / 平 / 负",
                  "对 V7 胜 / 平 / 负"], rows)
    validation_outcomes(lines, frame.checked, frame.unadjusted_vs_v4, frame.v8_vs_v4, frame.v8_vs_unadjusted)
    lines.extend(["## 至少一次列集不同的数据集", "",
                  "按数据集与指标汇总全部选列种子，包含同列集的零差值。", ""])
    table(lines, ["数据集", "指标", "输入", "次数", "对 V6 胜 / 平 / 负", "平均差",
                  "对 V4 胜 / 平 / 负", "平均差", "对 V7 胜 / 平 / 负", "平均差"], (
        [name, metric, g.case_id.nunique(), len(g),
         *(v for b in LABELS for d in [g["v8_vs_" + b]] for v in (wtl(d), f"{d.mean():+.6f}"))]
        for (name, metric), g in frame.groupby(["dataset", "metric"])
        if g.exchanged_unadjusted.any() or g.exchanged_v7.any()))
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
