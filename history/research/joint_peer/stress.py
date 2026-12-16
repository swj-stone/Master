"""Score V14 on the previous five synthetic panels, outside the timing experiment."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.joint_peer.report import table, wtl
from research.joint_peer.selector import COUNTERS, select_v14
from research.press_peer import stress as previous
from research.press_peer.selector import select_v13


DIGESTS = {
    "stress": "6d50aebdfe41d12f654656fb7a122d9d3a5516d0bfa44012871b04901123f469",
    "challenge": "8cefb33a0683ec0f700e3c5b58ed2e167ddfd0548ab3e5ede1f870d95beec8b2",
    "mixed": "e5189e1811befb6986dded5c14e43d02eddab26d65acb1d023afd6eac4d9fe55",
    "near_pairs": "210ebf0c9c07e3aeda48119de7771c020a59c9ebd7cba1e61bdbe472ca3d66db",
    "contrast": "3eee4ba8121ae1f50db7f2302fa3ba8d3d0956a5f6734d2e4ecd16ab0060c147",
}


def experiments(panel):
    source = Path(previous.__file__).parent / "evidence" / (panel+".csv")
    if sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGESTS[panel]:
        raise ValueError(f"Archive changed for {panel}")
    old = pd.read_csv(source, keep_default_na=False, float_precision="round_trip").set_index(previous.KEY)
    seen = set()
    for key, x, y, kind, score in previous.cases(panel):
        seed, p, task, design, copies = key
        if key in seen:
            raise ValueError(f"Repeated key {key}")
        seen.add(key)
        ref = old.loc[key]
        n = previous.small.N_TRAIN
        args, kw = (x[:n], y[:n]), dict(seed=seed, task=task)
        cols, info = select_v14(*args, **kw)
        plain = select_v14(*args, joint=False, **kw)[0]
        no_prune = select_v14(*args, prune=False, **kw)[0]
        arms = dict(v14=cols, independent=plain, v8=select_v8(*args, **kw)[0], v13=select_v13(*args, **kw)[0])
        if (not np.array_equal(cols, no_prune) or any(len(ids)!=ref.k or
                not np.array_equal(ids, np.unique(ids)) for ids in arms.values())
                or len(np.setdiff1d(cols, arms["v8"]))!=info["accepted"]):
            raise ValueError(f"Incorrect support at {key}")
        stats = score(x, y, arms, task)
        if not np.allclose([stats["score_v8"], stats["score_v13"]], [ref.score_v8, ref.score_v13],
                           rtol=1.e-11, atol=1.e-11):
            raise ValueError(f"Prior scores changed at {key}")
        for code, ids in arms.items():
            if panel == "near_pairs":
                stats["both_"+code] = int(np.isin(kind, ids).all())
            else:
                movement = previous.designs.movement(kind, arms["v8"], ids)
                stats.update({k+"_"+code: movement[k] for k in ("duplicate_in","noise_in","lost","found")})
        yield dict(zip(previous.KEY, key), panel=panel, k=len(cols),
                   **{k: info[k] for k in COUNTERS}, **stats,
                   **{k: ref[k] for k in old if k.startswith("score_") and k not in stats})
    if set(old.index)!=seen or len(seen)!=previous.PANELS[panel][0]:
        raise ValueError(f"Incomplete replay of {panel}")


def run(folder):
    records = []
    with threadpool_limits(1):
        for key in previous.PANELS:
            records.extend(experiments(key))
            print(key, len(records), flush=True)
    data = pd.DataFrame(records)
    lines = ["# 原有 1,728 组合成配置复测", "",
             "复用 V13 的五类生成过程及原始种子。每组 768 行训练、768 行测试。训练标准化后拟合带截距的岭模型，"
             "斜率惩罚为 √768。回归取 R²，二分类取平衡准确率。与正式实验分开，不计时。"
             "V8、V13、V14 和逐对判断重新选列并拟合，核对 V8 与 V13 的历史得分。其他对照复用归档得分。"
             "已核对关闭剪枝时列集相同。逐对判断仅将联合目标的非对角项置零。", ""]
    groups = data.groupby("panel", sort=False)
    table(lines, ["条件", "组数", "实际换列组数", "提案数", "接受数", "对 V8 胜 / 平 / 负",
                  "对 V13 胜 / 平 / 负", "对逐对判断胜 / 平 / 负"], (
        [previous.PANELS[name][1], len(g), g.accepted.gt(0).sum(), g.proposed.sum(), g.accepted.sum(),
         *(wtl(g.score_v14-g["score_"+code]) for code in ("v8","v13","independent"))]
        for name, g in groups))
    lines.extend(["## 相对 V8 的来源变化", "",
                  "统计换入的额外同源弱测量、无关列、失去最后一列的弱信号源、此前缺失而找回的弱信号源。"
                  "强信号的多列测量不算作弱源。以下按配置求和，多个配置可能共用同一组随机变量。", ""])
    table(lines, ["条件", "方法", "重复换入", "换入噪声", "失去的弱源", "找回的弱源"], (
        [previous.PANELS[name][1], label, *(int(g[k+"_"+code].sum()) for k in ("duplicate_in","noise_in","lost","found"))]
        for name, g in groups if name!="near_pairs"
        for code, label in (("v14","V14"), ("independent","逐对判断"), ("v13","V13"))))
    lines.extend(["## 相近观测", "", "下表给出两列同时保留的配置数。额外测量有时携带独立信息。", ""])
    table(lines, ["条件", "配置", "V8", "V13", "V14", "逐对判断", "V14 对 V8 胜 / 平 / 负"], (
        [previous.LABELS["near_pairs"][design], len(g),
         *(int(g["both_"+c].sum()) for c in ("v8","v13","v14","independent")), wtl(g.score_v14-g.score_v8)]
        for design, g in data[data.panel.eq("near_pairs")].groupby("design")))
    lines.extend(["[逐组明细](stress.csv) · [生成条件与来源标注](../../press_peer/evidence/stress.md)", ""])
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder/"stress.csv", index=False)
    (folder/"stress.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
