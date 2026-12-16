"""Replay the five V14 synthetic panels and isolate the effect of V15's width choice."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.fused_peer.selector import select_v4
from research.joint_peer.report import table, wtl
from research.joint_peer.selector import COUNTERS as OLD_COUNTERS, select_v14
from research.press_peer import stress as previous
from research.triage_peer.selector import COUNTERS, select_v15


ARCHIVE = Path(__file__).resolve().parents[1] / "joint_peer/evidence/stress.csv"
DIGEST = "34688ad471a171f24fc98e97eb50e4fe03989857aa053fe853902c63a114d408"
KEY = ["panel", *previous.KEY]
METHODS = {"v15": "V15", "fixed": "禁止缩宽", "vote": "同宽纯投票", "v14": "V14", "v8": "V8"}
TASKS = {"classification": "平衡准确率", "regression": "R²"}


def archive():
    if sha256(ARCHIVE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError(f"Changed V14 archive at {ARCHIVE}")
    old = pd.read_csv(ARCHIVE, keep_default_na=False, float_precision="round_trip")
    expected = {name: count for name, (count, _) in previous.PANELS.items()}
    if old.duplicated(KEY).any() or old.panel.value_counts().to_dict() != expected:
        raise ValueError("Missing or repeated synthetic controls")
    return old.set_index(KEY)


def diagnostics(panel, design, kind, arms):
    """Use source sets so that shrinking the support need not be a one-for-one exchange."""
    if panel == "near_pairs":
        return {"both_"+m: int(np.isin(kind, arms[m]).all()) for m in METHODS}
    hidden = {"contrast": {3, 4}, "mixed": {5, 6}}.get(panel, set())
    if panel == "challenge" and design in ("masked", "copies"):
        hidden = {1, 2, 3, 4}
    sources = previous.designs.sources
    base = arms["v8"]
    before = sources(kind[base])
    stats = dict(available=len(sources(kind)), hidden_available=len(hidden-before))
    for m in METHODS:
        cols = arms[m]
        chosen = kind[cols]
        after = sources(chosen)
        added = kind[np.setdiff1d(cols, base, assume_unique=True)]
        kept = kind[np.intersect1d(cols, base, assume_unique=True)]
        values = dict(strong=int((chosen < 0).sum()), noise=int((chosen == 0).sum()),
                      distinct=len(after), duplicates=int((chosen > 0).sum())-len(after),
                      lost=len(before-after), found=len(after-before), hidden_found=len((after-before) & hidden),
                      noise_in=int((added == 0).sum()),
                      duplicate_in=int((added > 0).sum())-len(sources(added)-sources(kept)))
        stats.update({k+"_"+m: v for k, v in values.items()})
    return stats


def measure(key, x, y, kind, score, ref):
    panel, seed, p, task, design, _ = key
    n = previous.small.N_TRAIN
    args, kw = (x[:n], y[:n]), dict(seed=seed, task=task)
    trace = {}
    v15, info = select_v15(*args, **kw, trace=trace)
    fixed, ablation = select_v15(*args, **kw, fixed=True)
    v14, old = select_v14(*args, **kw)
    v8 = select_v8(*args, **kw)[0]
    v4 = select_v4(*args, **kw)[0]
    k = len(v15)
    # The unexchanged top K8 contains every top K15 column. On the V8 exchange
    # path there is no width reduction, so use V4 directly even if V8 changed.
    vote = v4
    if k < len(v4):
        if not np.array_equal(trace.get("base"), v4):
            raise ValueError(f"Different initial vote support at {key}")
        order = np.lexsort((v4, -trace["scores"]))
        vote = np.sort(v4[order[:k]])
    arms = dict(v15=v15, fixed=fixed, vote=vote, v14=v14, v8=v8, v4=v4)
    if not 0 < k <= ref.k <= p or any(old[c] != ref[c] for c in OLD_COUNTERS):
        raise ValueError(f"Invalid width or V14 replay at {key}")
    for m, cols in arms.items():
        if (len(cols) != (k if m in ("vote", "v15") else ref.k) or cols[0] < 0 or cols[-1] >= p
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid {m} support at {key}")
    for m, counts in (("v15", info), ("fixed", ablation)):
        if (counts["deleted"] != len(v8)-len(arms[m])
                or counts["accepted"] != len(np.setdiff1d(arms[m], v8))):
            raise ValueError(f"Incorrect {m} exchange count at {key}")
    stats = diagnostics(panel, design, kind, arms)
    # The archive leaves non-applicable fields blank, so pandas can read a
    # partially populated diagnostic column as text.
    if any(float(ref[c]) != value for c, value in stats.items() if c in ref):
        raise ValueError(f"Different V8 or V14 source labels at {key}")
    values = score(x, y, arms, task)
    if any(not np.isclose(values[c], ref[c], atol=1e-11, rtol=1e-11)
           for c in ("score_v4", "score_v8", "score_v14")):
        raise ValueError(f"Changed historical test scores at {key}")
    return dict(zip(KEY, key), k=k, k_v8=len(v8), same_vote=int(np.array_equal(v15, vote)),
                **{c: info[c] for c in COUNTERS}, **{c+"_fixed": ablation[c] for c in COUNTERS},
                **stats, **values)


def replay():
    old = archive()
    seen = set()
    for panel in previous.PANELS:
        for case, x, y, kind, score in previous.cases(panel):
            key = (panel, *case)
            if key in seen:
                raise ValueError(f"Repeated case {key}")
            seen.add(key)
            yield measure(key, x, y, kind, score, old.loc[key])
        print(panel, len(seen), flush=True)
    if seen != set(old.index):
        raise ValueError("Incomplete V14 replay")


def groups(data):
    yield "全部", data
    for panel, g in data.groupby("panel", sort=False):
        yield previous.PANELS[panel][1], g
    if data.deleted.gt(0).any():
        yield "其中 V15 缩宽", data[data.deleted.gt(0)]


def describe(data):
    lines = ["# V15 在原有 1,728 组合成配置上的表现", "",
             "沿用原有种子。每组只用前 768 行选列，按训练均值和标准差变换后，"
             "在这 768 行上拟合带截距的岭模型，斜率惩罚为 √768。其余 768 行仅用于测试。"
             "重算 V4、V8、V14 并核对历史测试分数。这里不计时，也不并入 426 组正式实验。", "",
             "禁止缩宽保留 V15 的换列机制，列数固定为 V8 的列数。同宽纯投票直接采用 V15 的列数，"
             "按 V4 原始票分从高到低保留，平分时优先小列号，不进行换列。"
             "下表的得分为组内均值。缩宽行是全部配置的子集。", ""]
    table(lines, ["条件", "指标", "组数", "V8 平均列数", "V15 平均列数", *METHODS.values()], (
        [label, TASKS[task], len(g), f"{g.k_v8.mean():.2f}", f"{g.k.mean():.2f}",
         *(f"{g['score_'+m].mean():.5f}" for m in METHODS)]
        for label, frame in groups(data) for task, g in frame.groupby("task")))
    lines.extend(["## 配对比较", "", "胜平负以 V15 为准，绝对差不超过 10⁻¹² 计平。", ""])
    table(lines, ["条件", "组数", "缩宽组数", "与同宽纯投票异列组数", "对禁止缩宽", "对同宽纯投票", "对 V14", "对 V8"], (
        [label, len(g), int(g.deleted.gt(0).sum()), int(g.same_vote.eq(0).sum()),
         *(wtl(g.score_v15-g["score_"+m]) for m in ("fixed", "vote", "v14", "v8"))]
        for label, g in groups(data)))
    lines.extend(["## 选到的信号与噪声", "",
                  "前四类有逐列来源标注。强源测量按列数计。弱源按不同来源数计，同一弱源多出的测量单列计数。"
                  "丢失、找回及其中的零边际弱源均以 V8 为参照。各项按配置求和，不同配置可能共用随机变量。", ""])
    fields = ("strong", "distinct", "duplicates", "noise", "lost", "found", "hidden_found")
    table(lines, ["条件", "方法", "强源测量", "不同弱源", "同源额外测量", "无关列", "丢失弱源", "找回弱源", "其中零边际"], (
        [label, title, *(int(g[c+"_"+m].sum()) for c in fields)]
        for label, g in groups(data[data.panel.ne("near_pairs")]) for m, title in METHODS.items()))
    lines.extend(["## 相近列对", "",
                  "这里仅标注两列。下表统计同时选中两列的组数。第三种设计可从两列的差值中恢复额外信号。", ""])
    table(lines, ["设计", "原始列数", "组数", *METHODS.values(), "对禁止缩宽胜 / 平 / 负"], (
        [previous.LABELS["near_pairs"][name], p, len(g),
         *(int(g["both_"+m].sum()) for m in METHODS), wtl(g.score_v15-g.score_fixed)]
        for (name, p), g in data[data.panel.eq("near_pairs")].groupby(["design", "p"])))
    lines.extend(["[逐组结果](stress.csv) · [原始设计](../../press_peer/evidence/stress.md)", ""])
    return "\n".join(lines)


def run(folder):
    with threadpool_limits(1):
        data = pd.DataFrame(replay())
    report = describe(data)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder/"stress.csv", index=False)
    (folder/"stress.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
