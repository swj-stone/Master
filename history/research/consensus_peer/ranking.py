"""Sensitivity of the method ranking to dataset weights and practical time savings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.consensus_peer.report import EPS, METHODS, eligible, load_arms, table, time_ratio


def rankings(arms):
    full = arms["full"]
    scopes = {"all": full.index, "wide": full.index[full.p.gt(2048)],
              "extra": full.index[full.panel.ne("main")],
              "classification": full.index[full.task.ne("regression")],
              "regression": full.index[full.task.eq("regression")]}
    for scope, ids in scopes.items():
        ref = full.loc[ids]
        names = ref.dataset
        n = names.nunique()
        # Sample dataset names in blocks. Each draw is shared by every method.
        weights = np.random.default_rng(867932).multinomial(n, np.full(n, 1/n), size=10000)
        for saving in (0, .10):
            ok = {}
            for name, rows in arms.items():
                if name != "full":
                    a = rows.loc[ids]
                    ok[name] = eligible(a, ref) & (time_ratio(a, ref) < 1-saving)
            hits = pd.DataFrame(ok)
            by_name = hits.groupby(names, sort=True).mean()
            diff = by_name.rsub(by_name["v9"], axis=0)
            bootstrap = np.einsum("ij,jk->ik", weights, diff.to_numpy()) / n
            low, high = np.quantile(bootstrap, [.025, .975], axis=0)
            remaining = by_name.sum() - by_name
            tied = remaining.ge(remaining.max(axis=1) - EPS, axis=0)
            for j, name in enumerate(hits):
                yield dict(scope=scope, minimum_saving=saving, method=name, cases=len(ids),
                           datasets=n, joint=int(hits[name].sum()), balanced=by_name[name].mean(),
                           v9_minus_other=diff[name].mean(), low=low[j], high=high[j],
                           best_after_omitting_one=int(tied[name].sum()))


def describe(data):
    lines = ["# 哪个版本的达标率最高", "",
             "所有对照均需实际删列且测试得分相对全特征最多下降 0.02。省时要求在两轮分别检验。"
             "配置等权时直接计数。数据集等权时先对同一数据集名称下所有配置求平均，再对名称求平均。"
             "表格按配置达标数排序，同数时按名称等权的达标率排序。"
             "两种计权均在所有配置使用同一个方法，不允许按测试得分切换。", "",
             "每次去掉一个名称及其全部配置，再按剩余数据集等权排序。末列统计获得最高达标率的次数，含并列。"
             "配对差以百分点计，括号内为按名称有放回抽样 10,000 次的第 2.5 和 97.5 百分位。"
             "不同名称可能共享原始数据或生成机制，结果反映对样本构成的敏感性。"
             "该计算没有模拟重跑计时的噪声，也没有对多方法筛选进行校正。", ""]
    scopes = {"all": "全部", "wide": "超过 2,048 列", "extra": "补充",
              "classification": "分类", "regression": "回归"}
    for (scope, saving), group in data.groupby(["scope", "minimum_saving"], sort=False):
        n, d = int(group.cases.iloc[0]), int(group.datasets.iloc[0])
        g = group.sort_values(["joint", "balanced"], ascending=False)
        lines.extend([f"## {scopes[scope]}，两轮均省时超过 {saving:.0%}", ""])
        table(lines, ["方法", f"达标 / {n}", "名称等权", "名称等权 V9 减该方法（百分点）", f"去一后最高 / {d}"], (
            [METHODS[r.method], r.joint, f"{r.balanced:.1%}",
             "—" if r.method == "v9" else f"{100*r.v9_minus_other:+.2f} ({100*r.low:+.2f}, {100*r.high:+.2f})",
             r.best_after_omitting_one] for r in g.itertuples()))
    lines.extend(["[分组数值](ranking.csv)", ""])
    return "\n".join(lines)


def run(folder):
    frame = pd.DataFrame(rankings(load_arms(folder / "paired.csv")))
    frame.to_csv(folder / "ranking.csv", index=False)
    (folder / "ranking.md").write_text(describe(frame), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
