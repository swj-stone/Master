"""Post-hoc price sensitivity on paired splits and the archived alternative selector seeds."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.triage_peer.benchmark import clock, compare_arrays, panels, registry, v2
from research.triage_peer.report import EPS, load_arms, table, wtl
from research.triage_peer.selector import PRICE, select_v15
from research.triage_peer.stability import SEEDS

HALF = partial(select_v15, price=PRICE/2)
OPS = {"v8": select_v8, "v15": select_v15, "half": HALF}
NAMES = {"v8": "V8", "v15": "V15", "half": "权重减半", "marginal": "减半版同宽边际"}


def inputs(ref):
    for ix, (case, i, panel) in enumerate(registry.inputs(set(ref.index)), 1):
        row = ref.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Input mismatch at {i}")
        if ix % 100 == 0:
            print(f"Input {ix}/{len(ref)}", flush=True)
        yield case, i


def measure(arms, audit):
    for case, i in inputs(arms["v8"]):
        width = int(audit.at[i, "k_half_price"])
        methods = dict(**OPS, marginal=partial(v2.select_marginal, width=width))
        calls = {k: partial(clock.deploy, case, "single", width, fn) for k, fn in methods.items()}
        refs = {k: call()[0] for k, call in calls.items()}
        meta = {}
        for k, (cols, pred, decision) in refs.items():
            score = float(case.score(pred, decision))
            digest = panels.bench.digest(cols)
            if k in arms:
                if digest != arms[k].at[i,"cols_sha"] or score != arms[k].at[i,"score"]:
                    raise ValueError(f"Historical result mismatch at {i}, {k}")
            elif len(cols) != width or not np.isfinite(score):
                raise ValueError(f"Invalid width or score at {i}, {k}")
            if k == "half" and score != audit.at[i,"half_price"]:
                raise ValueError(f"Did not reproduce half-price result at {i}")
            meta[k] = dict(k=len(cols), score=score, cols_sha=digest)
        order = np.random.default_rng([546741, i]).permutation(list(calls))
        for block in (0, 1):
            for rep in range(3):
                perm = np.roll(order, rep)
                for pos, k in enumerate(perm if block == 0 else perm[::-1]):
                    out, selection, total = calls[k]()
                    compare_arrays(out, refs[k])
                    if not 0 <= selection <= total or total <= 0:
                        raise ValueError(f"Invalid time at {i}")
                    yield dict(case_id=i, method=k, block=block, rep=rep, position=pos,
                               **meta[k], select_ms=selection, total_ms=total)


def seeds(ref, old):
    for case, i in inputs(ref):
        x, cache = case.selection_X(), {}
        for seed in SEEDS:
            row = old.loc[(i, seed)]
            cols, info = HALF(x, case.y, task=case.task, seed=seed)
            key = panels.bench.digest(cols)
            if len(cols) + info["deleted"] != row.k:
                raise ValueError(f"Wrong width at {i}, {seed}")
            for name in ("v8", "v15"):
                score = row["score_"+name]
                if pd.notna(score) and cache.setdefault(row["cols_"+name], score) != score:
                    raise ValueError(f"Historical score mismatch at {i}")
            out = dict(case_id=i, seed=seed, k=int(row.k), k_half=len(cols), cols_half=key)
            if key == row.cols_v8 == row.cols_v15:
                out.update(half_vs_v8=0., half_vs_v15=0.)
            else:
                if key not in cache:
                    cache[key] = float(case.score(*case.predict(cols)))
                if row.cols_v8 not in cache:
                    base = select_v8(x, case.y, task=case.task, seed=seed)[0]
                    if panels.bench.digest(base) != row.cols_v8:
                        raise ValueError(f"V8 mismatch at {i}")
                    cache[row.cols_v8] = float(case.score(*case.predict(base)))
                out.update(half_vs_v8=cache[key]-cache[row.cols_v8],
                           half_vs_v15=cache[key]-cache[row.cols_v15])
            if not np.isclose(out["half_vs_v8"]-out["half_vs_v15"], row.v15_vs_v8, atol=EPS, rtol=0):
                raise ValueError(f"Nonfinite or unpaired scores at {i}, {seed}")
            yield out


def describe(folder, arms, raw, tested):
    cols = ["dataset","task","p","n_train","metric"]
    result = arms["full"][cols+["score"]].copy()
    for name in NAMES:
        g = raw[raw.method.eq(name)]
        z = g.groupby("case_id")
        result["k_"+name] = z.k.first()
        result["score_"+name] = z.score.first()
        for field in ("select_ms", "total_ms"):
            both = g.groupby(["case_id","block"])[field].median().unstack()
            result[field+"_"+name] = both.mean(axis=1)
            if field == "total_ms":
                result[name+"_0"], result[name+"_1"] = both[0], both[1]
    if result.isna().any().any():
        raise ValueError("Incomplete paired observations")
    result.to_csv(folder/"sensitivity.csv")
    lines = ["# 耗时权重减半的探索性复测", "",
             "在查看主实验的消融结果后，单独复测 γ = 0.125。正式 V15 仍用 γ = 0.25。"
             "同一进程内每组预热四种方法，随机排列并轮换三次，再按每次的反序重复。"
             "数值库限制单线程。总耗时包含选列、取列、预处理、训练和预测。"
             "每个方向取三次中位数再平均。计时比较只使用本表同轮结果。"
             "同宽边际法直接获得减半版列数。未在此轮重新计时全特征，故不计算三项达标。"
             "所有数据和种子均在此前使用过，复测用于敏感性分析。", ""]
    slices = [("全部", result), ("去掉 ISOLET", result[result.dataset.ne("isolet")]),
              ("超过 2,048 列", result[result.p.gt(2048)]),
              ("至少 5,000 行", result[result.n_train.ge(5000)]),
              ("回归", result[result.task.eq("regression")]), ("分类", result[result.task.ne("regression")])]
    table(lines, ["范围", "方法", "组数", "较 V8 少选总列数", "删列且对全特征损失 ≤0.02",
                  "选列合计 ms", "总计 ms", "相对 V8 得分胜 / 平 / 负", "升 / 降至少 0.02"], (
        [label, title, len(g), (g.k_v8-g["k_"+name]).sum(),
         (g["k_"+name].lt(g.p) & (g.score-g["score_"+name]).le(.02+EPS)).sum(),
         f"{g['select_ms_'+name].sum():.3f}", f"{g['total_ms_'+name].sum():.3f}", wtl(d),
         f"{d.ge(.02-EPS).sum()} / {d.le(-.02+EPS).sum()}"]
        for label,g in slices for name,title in NAMES.items() for d in [g["score_"+name]-g.score_v8]))
    lines.extend(["## 减半版直接比较", "",
                  "快和慢均要求两个方向的计时结果一致。耗时比为逐配置比值的中位数。", ""])
    table(lines, ["范围", "对照", "得分胜 / 平 / 负", "快", "慢", "耗时比", "省时合计 ms"], (
        [label, title, wtl(g.score_half-g["score_"+name]),
         (g.half_0.lt(g[name+"_0"]) & g.half_1.lt(g[name+"_1"])).sum(),
         (g.half_0.gt(g[name+"_0"]) & g.half_1.gt(g[name+"_1"])).sum(),
         f"{(g.total_ms_half/g['total_ms_'+name]).median():.4f}",
         f"{(g['total_ms_'+name]-g.total_ms_half).sum():+.3f}"]
        for label,g in slices for name,title in NAMES.items() if name!="half"))
    lines.extend(["## 更换选列种子", "",
                  "沿用 332 份不同输入和每份的八个选列种子，预测器和划分固定。"
                  "测试分差按减半版减对照计算。先在每份输入内取平均后再计输入胜平负。", ""])
    table(lines, ["范围", "对照", "次数", "逐次胜 / 平 / 负", "升 / 降至少 0.02", "输入胜 / 平 / 负"], (
        [label, NAMES[name], len(g), wtl(d), f"{d.ge(.02-EPS).sum()} / {d.le(-.02+EPS).sum()}",
         wtl(d.groupby(g.case_id).mean())]
        for label,window in slices for g in [tested[tested.case_id.isin(window.index)]]
        for name in ("v8","v15") for d in [g["half_vs_"+name]]))
    lines.extend(["[逐组](sensitivity.csv) · [计时](price-clocks.csv.gz) · [种子差值](price-seeds.csv)", ""])
    (folder/"sensitivity.md").write_text("\n".join(lines), encoding="utf8")


def run(folder, reuse):
    arms = load_arms(folder/"paired.csv")
    def read(filename):
        return pd.read_csv(folder/filename, keep_default_na=False, na_values=[""], float_precision="round_trip")
    path = "price-clocks.csv.gz"
    if reuse:
        raw = read(path)
    else:
        audit = read("audit.csv").set_index("case_id")
        raw = pd.DataFrame(measure(arms, audit))
        raw.to_csv(folder/path, index=False, compression={"method":"gzip","mtime":0})
    order = raw.pivot(index=["case_id","method","rep"], columns="block", values="position")
    if (len(raw) != 426*4*6 or not order.sum(axis=1).eq(3).all()
            or raw.duplicated(["case_id","block","rep","position"]).any()):
        raise ValueError("Incomplete timing schedule")
    unique = arms["v8"].drop_duplicates(list(panels.HASHES))
    old = read("stability.csv").set_index(["case_id","seed"])
    tested = pd.DataFrame(seeds(unique, old))
    if len(tested) != 2656 or not tested.set_index(["case_id","seed"]).sort_index().index.equals(old.sort_index().index):
        raise ValueError("Incomplete seed ablation")
    tested.to_csv(folder/"price-seeds.csv", index=False)
    describe(folder, arms, raw, tested)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--reuse-clocks", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.evidence, args.reuse_clocks)
