"""Post hoc fixed-support diagnostic of the ridge weight on repeated measurements."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from research.joint_peer.report import table, wtl
from research.joint_peer.selector import select_v14
from research.joint_peer.wide_test import DESIGNS, KEY, N_TRAIN, challenge


def score(x, y, task, columns, marked, mass):
    n = N_TRAIN
    z = x[:, columns]
    z = (z-z[:n].mean(axis=0))/z[:n].std(axis=0)
    if mass and marked.any():
        z[:, marked] *= np.sqrt(mass / marked.sum())
    train = z[:n]
    gram = train @ train.T
    gram.flat[::n+1] += np.sqrt(n)
    mean = y[:n].mean()
    pred = z[n:] @ (train.T @ solve(gram, y[:n]-mean, assume_a="pos")) + mean
    truth = y[n:]
    if task == "regression":
        value = 1.-np.sum((pred-truth)**2)/np.sum((truth-truth.mean())**2)
    else:
        value = .5*((pred[truth>0]>0).mean()+(pred[truth<0]<=0).mean())
    return value, pred


def cases(reference):
    for seed, bg, design, x, train, y, task, order in challenge():
        key = (seed, bg, design, task)
        previous = reference.loc[key]
        args, kw = (train, y[:N_TRAIN]), dict(task=task, seed=seed)
        out = dict(zip(KEY, key))
        kept = {}
        for method in ("v14", "independent"):
            cols = select_v14(*args, joint=method=="v14", **kw)[0]
            kept[method] = cols
            selected = order[cols]
            marked = (selected>=8) & (selected<12)
            out["count_"+method] = int(marked.sum())
            if len(cols)!=previous.k or max(0,marked.sum()-1)!=previous["excess_"+method]:
                raise ValueError(f"Support mismatch at {key}")
            for mass in (0,1,4):
                value, pred = score(x,y,task,cols,marked,mass)
                if not mass and abs(value-previous["score_"+method])>1.e-11:
                    raise ValueError(f"Changed original scores at {key}")
                out[f"score_{method}_{mass}"] = value
                if mass and design=="exact" and marked.any():
                    # Combining equal columns should give the same predictions.
                    one = np.sort(np.r_[cols[~marked],cols[marked][0]])
                    _, collapsed = score(x,y,task,one,np.isin(one,cols[marked]),mass)
                    np.testing.assert_allclose(pred, collapsed, rtol=1.e-10, atol=1.e-10)
        extra = np.setdiff1d(kept["v14"], kept["independent"])
        out["extra"] = len(extra)
        out["extra_noise"] = int((order[extra]>=14).sum())
        yield out


def run(folder):
    ref = pd.read_csv(folder/"wide_test.csv", keep_default_na=False).set_index(KEY)
    with threadpool_limits(1):
        data = pd.DataFrame(cases(ref))
    if len(data)!=128 or data.duplicated(KEY).any():
        raise ValueError("Missing repeated-measurement diagnostics")
    lines = ["# 重复列与岭惩罚的事后对照", "",
             "保持 128 个重复源配置的划分、已选列号、模型和标签不变。用生成器给出的来源标记，"
             "在标准化之后把同一隐藏源 C 的 r 个测量各乘以 √(a/r)。其余列保持原尺度。"
             "未选中该来源时不作处理。只在这项诊断里使用来源标记，未据此调整 V14。", "",
             "当各测量完全相同时，合计系数为 β 的最小岭代价为 λβ²/a。"
             "原始尺度给出 a=r。统一到 a=1 或 4 可以分别比较两种惩罚强度下的得分差。"
             "完全重复时，已逐组核对缩放后预测与合并成一个同权方向后的预测一致。"
             "近似重复时，缩放还改变了各测量噪声的作用。", "",
             "逐对判断和 V14 用同一批提案，保持相同列数。下表将每种任务的密集与稀疏背景合并，"
             "按 V14 减逐对判断计算。重算原始模型后核对归档分数。", ""]
    table(lines, ["重复类型","指标","配置","同源总权重 a","V14","逐对","平均差","V14 胜 / 平 / 负"], (
        [DESIGNS[design], "R²" if task=="regression" else "平衡准确率",len(g), mass or "原尺度",
         f"{v.mean():.6f}", f"{s.mean():.6f}", f"{(v-s).mean():+.6f}", wtl(v-s)]
        for (design,task),g in data.groupby(["design","task"])
        for mass in (0,1,4)
        for v,s in [(g[f"score_v14_{mass}"],g[f"score_independent_{mass}"])]))
    lines.extend(["",f"在两套等宽列集中，累计 {data.extra.sum()} 列仅由 V14 选入，"
                  f"其中 {data.extra_noise.sum()} 列属于生成器标记的背景噪声。"
                  "改变惩罚后剩余的差值还受到这些替代列及具体测量差异的影响。", "",
                  "[明细](penalty.csv) · [原始对照](wide_test.md)", ""])
    data.to_csv(folder/"penalty.csv", index=False)
    (folder/"penalty.md").write_text("\n".join(lines), encoding="utf8")
    print("Verified fixed-support controls on 128 configurations.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
