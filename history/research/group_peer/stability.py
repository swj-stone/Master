"""Repeat V16 on the archived splits with the eight alternative selection seeds."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.triage_peer import stability as previous
from research.triage_peer.selector import COUNTERS as OLD_COUNTERS, select_v15
from research.triage_peer.stability import EPS, INDEX, SEEDS, panels, registry, table, wtl


DIGEST = "4573d62a966cc52d3955a0ba1fe4c32a94e31f38d2a202b3f0ed6297bd2d6444"
LABELS = {"v15": "V15", **previous.LABELS}
META = ["panel", "cohort", "dataset", "metric", "task", "p", "n_train"]


def reference(ref):
    path = Path(previous.__file__).parent/"evidence/stability.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError("Changed V15 stability archive")
    # Preserve the literal dataset name "null" and blanks for identical supports.
    old = pd.read_csv(path, keep_default_na=False, na_values=[""],
                      float_precision="round_trip").set_index(INDEX).sort_index()
    if len(ref) != 332 or len(SEEDS) != 8 or not old.index.equals(pd.MultiIndex.from_product([ref.index, SEEDS])):
        raise ValueError("Invalid V15 input or seed coverage")
    aligned = ref.loc[old.index.get_level_values("case_id"), META].reset_index(drop=True)
    if not old[META].reset_index(drop=True).equals(aligned):
        raise ValueError("Unpaired V15 stability metadata")
    return old


def trial(case, x, seed, old, cache):
    from research.group_peer.selector import COUNTERS, select_v16

    digest = panels.bench.digest
    kw = dict(seed=seed, task=case.task)
    cols, info = select_v16(x, case.y, **kw)
    key = digest(cols)
    restored = len(cols)-old.k_v15
    if (not 0 < old.k_v15 <= len(cols) <= old.k <= old.p or cols[0] < 0 or cols[-1] >= old.p
            or not np.array_equal(cols, np.unique(cols)) or info["offered"] != old.deleted
            or old.k-len(cols) != info["deleted"] or (key != old.cols_v15) != (restored > 0)
            or any(info[k] != old[k] for k in OLD_COUNTERS if k != "deleted")):
        raise ValueError(f"Invalid group decision at {case.key}, {seed}")
    if restored:
        before = select_v15(x, case.y, **kw)[0]
        base = previous.select_v8(x, case.y, **kw)[0]
        added = np.setdiff1d(cols, before, assume_unique=True)
        if (digest(before) != old.cols_v15 or digest(base) != old.cols_v8
                or len(added) != restored or not np.isin(added, base).all()):
            raise ValueError(f"Unexpected replacement at {case.key}, {seed}")
    result = dict(k=old.k, k_v15=old.k_v15, k_v16=len(cols), restored=restored, cols_v16=key,
                  **{k: info[k] for k in COUNTERS})
    for name in LABELS:
        h, score = old["cols_"+name], old["score_"+name]
        if pd.notna(score) and (not np.isfinite(score) or cache.setdefault(h, score) != score):
            raise ValueError(f"Inconsistent archive at {case.key}, {seed}, {name}")
        result["cols_"+name] = h
    if key not in cache and any(key != result["cols_"+m] for m in LABELS):
        cache[key] = float(case.score(*case.predict(cols)))
    result["score_v16"] = cache.get(key, np.nan)
    for name in LABELS:
        h = result["cols_"+name]
        result["score_"+name] = cache.get(h, np.nan)
        d = 0. if h == key else result["score_v16"]-result["score_"+name]
        if not np.isfinite(d):
            raise ValueError(f"Missing score for distinct supports at {case.key}, {seed}")
        result["v16_vs_"+name] = d
    result["v15_vs_v8"] = old.v15_vs_v8
    if abs(result["v16_vs_v8"]-result["v16_vs_v15"]-old.v15_vs_v8) > EPS:
        raise ValueError(f"Unpaired score differences at {case.key}, {seed}")
    return result


def trials(ref, old):
    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if row.panel != panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Changed inputs at case {i}")
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            result = trial(case, x, seed, old.loc[(i, seed)], cache)
            yield dict(case_id=i, seed=seed, **row[META].to_dict(), **result)
        if ix % 100 == 0:
            print(f"{ix}/{len(ref)} inputs", flush=True)


def describe(d):
    lines = ["# V16 更换选列种子", "",
             f"按训练和测试特征及目标的哈希去重，保留最小配置编号。332 份输入各用种子 {SEEDS.start} 至 "
             f"{SEEDS.stop-1}，共 2,656 次。固定训练与测试划分、预测器和模型种子。"
             "对照取自 [V15 复测](../../triage_peer/evidence/stability.md)。恢复列时重建 V8 和 V15 核验。"
             "相同输入与列集复用得分，新列集重新训练。所有方法列集均相同时可略去绝对得分，分差记零。"
             "本项不计时。", "",
             "胜平负按 V16 得分减对照得分计算，绝对差至多 10⁻¹² 计平。"
             "先对同一份输入的八个种子求均值，再统计输入均值的胜平负。最后一列计至少六次胜或负的输入数。"
             "各分组可重叠，重复使用同一测试集的结果并非独立观测。", ""]
    groups = [("全部", d), ("主实验", d[d.panel.eq("main")]), ("补充", d[d.panel.ne("main")]),
              ("分类", d[d.task.ne("regression")]), ("回归", d[d.task.eq("regression")]),
              ("超过 2,048 列", d[d.p.gt(2048)]), ("至少 5,000 训练行", d[d.n_train.ge(5000)])]
    rows = []
    for label, g in groups:
        for name in LABELS if label == "全部" else ("v8", "v15"):
            diff = g["v16_vs_"+name]
            means = diff.groupby(g.case_id).mean()
            wins, losses = (z.groupby(g.case_id).sum() for z in (diff.gt(EPS), diff.lt(-EPS)))
            rows.append([label, LABELS[name], len(means), len(g), g.cols_v16.ne(g["cols_"+name]).sum(),
                         wtl(diff), f"{diff.ge(.02-EPS).sum()} / {diff.le(-.02+EPS).sum()}", wtl(means),
                         f"{wins.ge(6).sum()} / {losses.ge(6).sum()}"])
    table(lines, ["范围", "对照", "输入", "次数", "列集不同", "逐次胜 / 平 / 负", "升 / 降至少 0.02",
                  "输入均值胜 / 平 / 负", "至少 6 胜 / 负"], rows)
    lines.extend(["## 对 V15 删除决定的调整", "",
                  "恢复数指 V16 比 V15 多保留的列。降分达到 0.02 均以 V8 为参照，按配置和种子计数。"
                  "挽回表示 V15 曾下降至少 0.02 而 V16 未达到该降幅，新增则相反。", ""])
    parts = [*groups, ("V15 缩宽", d[d.offered.gt(0)]), ("恢复列", d[d.restored.gt(0)]),
             ("仅恢复部分", d[d.restored.gt(0) & d.deleted.gt(0)]),
             ("恢复全部", d[d.restored.gt(0) & d.deleted.eq(0)])]
    table(lines, ["范围", "次数", "启动评估", "恢复组数", "V15 删列合计", "恢复合计", "V16 删列合计",
                  "对 V15 胜 / 平 / 负", "降分 ≥0.02 V15 / V16", "挽回 / 新增"], (
        [label, len(g), g.checked.sum(), g.restored.gt(0).sum(), g.offered.sum(), g.restored.sum(),
         g.deleted.sum(), wtl(g.v16_vs_v15), f"{a.sum()} / {b.sum()}", f"{(a & ~b).sum()} / {(b & ~a).sum()}"]
        for label, g in parts if len(g)
        for a, b in [(g.v15_vs_v8.le(-.02+EPS), g.v16_vs_v8.le(-.02+EPS))]))
    lines.extend(["## 至少一次与 V8 或 V15 列集不同的数据集", "",
                  "按数据集和指标平均所有复测，包括未变化的配置。", ""])
    table(lines, ["数据集", "指标", "次数", "V15 删列", "恢复", "V16 删列", "对 V8 胜 / 平 / 负",
                  "平均差", "对 V15 胜 / 平 / 负", "平均差"], (
        [name, metric, len(g), g.offered.sum(), g.restored.sum(), g.deleted.sum(),
         wtl(g.v16_vs_v8), f"{g.v16_vs_v8.mean():+.6f}", wtl(g.v16_vs_v15), f"{g.v16_vs_v15.mean():+.6f}"]
        for (name, metric), g in d.groupby(["dataset", "metric"])
        if g.cols_v16.ne(g.cols_v8).any() or g.restored.gt(0).any()))
    return "\n".join([*lines, "[逐次记录](stability.csv)", ""])


def run(folder):
    from research.group_peer.report import load_arms

    ref = load_arms(folder/"paired.csv")["v8"].sort_index().drop_duplicates(list(panels.HASHES))
    old = reference(ref)
    with threadpool_limits(1):
        data = pd.DataFrame(trials(ref, old)).sort_values(INDEX)
    if not data.set_index(INDEX).index.equals(old.index):
        raise ValueError("Incomplete V16 seed coverage")
    data.to_csv(folder/"stability.csv", index=False)
    (folder/"stability.md").write_text(describe(data), encoding="utf8")
    print(f"Verified {len(data)} V16 seed trials.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
