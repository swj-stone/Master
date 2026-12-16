"""Post-hoc first-exchange sensitivity on all p > 2048 inputs, outside the timing run."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.adaptive_peer.diagnostic import moments
from research.fused_peer.selector import select_v4
from research.innovation_peer.benchmark import panels, registry
from research.innovation_peer.report import EPS, load_arms, table
from research.innovation_peer.test_selector import gate


def search(x, y, task, seed, base):
    """Direct ridge solves conditional on incumbents, stopping at the first exchange."""
    z, u, _, rank, noise = moments(x, y, task, seed, support=base)
    p, m = z.shape
    k = len(base)
    if not (3 <= k < p and m >= 2 and noise > 0):
        raise ValueError("Inactive for a reason other than the probe")
    pivot = base[np.argmax(rank[base])]
    probed = gate(z.T, base, pivot, seed)
    d = m + np.sqrt(m)
    factor = 1 + np.log1p((p - k) / 8)
    available = np.ones(p, dtype=bool)
    outsider = available.copy()
    outsider[base] = False
    path = []
    gram = np.empty((p, min(32, k - 1)))
    peak = 0.
    for t in range(gram.shape[1]):
        path.append(pivot)
        available[pivot] = False
        gram[:, t] = z @ z[pivot]
        cross = gram[:, :t+1]
        # z and u are already scaled by 1/sqrt(m + sqrt(m)).
        system = cross[path] + (np.sqrt(m) / d) * np.eye(t + 1)
        projected = np.linalg.solve(system, cross.T).T
        residual = u - projected @ u[path]
        diagonal = 1. - np.einsum("ij,ij->i", projected, cross)
        gain = np.einsum("ij,ij->i", residual, residual) / diagonal
        explained = (u[path] * np.linalg.solve(system, u[path])).sum()
        threshold = factor * (noise - m * explained / ((m-1)*d))
        if not (threshold > 0 and np.isfinite(gain).all() and diagonal.min() > 0):
            raise ValueError("Invalid conditional gain")
        inside = np.flatnonzero(available & ~outsider)
        weakest = inside[-1-np.argmin(gain[inside[::-1]])]
        peak = max(peak, (gain[outsider].max() - gain[weakest]) / threshold)
        gain[~available] = -np.inf
        pivot = int(np.argmax(gain))
        if gain[pivot] <= threshold:
            return probed, t+1, peak, "below_threshold", -1, -1
        if outsider[pivot]:
            if gain[pivot] <= gain[weakest] + threshold:
                return probed, t+1, peak, "small_margin", -1, -1
            return probed, t+1, peak, "first_exchange", weakest, pivot
    return probed, len(path), peak, "only_incumbents", -1, -1


def evaluate(arms):
    v7, v4 = arms["v7"], arms["v4"]
    for case, i, panel in registry.inputs(set(v7.index[v7.p.gt(2048)])):
        row = v7.loc[i]
        if panel != row.panel or panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
            raise ValueError(f"Archived input mismatch at {i}")
        x = case.selection_X()
        base = select_v4(x, case.y, task=case.task, seed=case.seed)[0]
        if panels.bench.digest(base) != v4.at[i, "cols_sha"]:
            raise ValueError(f"Different initial selection at {i}")
        probe, updates, peak, reason, drop, add = search(x, case.y, case.task, case.seed, base)
        if (int(probe) != row.activated or (probe and ((add >= 0 and updates <= 8) != (row.exchanged > 0)))):
            raise ValueError(f"Decision differs at {i}")
        score = v4.at[i, "score"]
        if add >= 0:
            changed = np.sort(np.where(base == drop, add, base))
            score = float(case.score(*case.predict(changed)))
        if not np.isfinite(score):
            raise ValueError(f"Invalid held-out score at {i}")
        yield dict(case_id=i, panel=panel, dataset=row.dataset, seed=row.seed, metric=row.metric,
                   p=row.p, k=row.k, activated=int(probe), steps=updates, stop=reason,
                   peak_margin_ratio=peak, drop=drop, add=add, score_v4=v4.at[i, "score"],
                   first_score=score, delta=score-v4.at[i, "score"])


def run(folder):
    arms = load_arms(folder / "paired.csv")
    data = pd.DataFrame(evaluate(arms))
    if set(data.case_id) != set(arms["v7"].index[arms["v7"].p.gt(2048)]) or not data.case_id.is_unique:
        raise ValueError("Incomplete wide screen")
    data.to_csv(folder / "wide.csv", index=False)
    lines = ["# 高维配置的首次换列诊断", "",
             f"共 {len(data)} 组超过 2,048 列的配置。正式算法中 {data.activated.sum()} 组启动条件更新。"
             "为定位瓶颈，离线跳过冗余探测，先执行原来的八步。八步均接纳初选列才继续到最多 32 步。"
             "保留增益门槛及选宽规则。每步直接解岭方程，在首次可换列时结束。", "",
             "只有换入第一列时才重新训练并在原测试集评分。首换得分相对 V4，未换列计平。"
             "这些事后诊断仅用于定位原因，未计入正式算法与耗时。", ""]
    rows = []
    for limit in [8, 32]:
        found = data["add"].ge(0) & data.steps.le(limit)
        stopped = ~found & data.steps.le(limit) & data.stop.ne("only_incumbents")
        rows.append([limit, int(found.sum()), int(stopped.sum()), int((~found & ~stopped).sum()),
                     int((data.peak_margin_ratio.gt(1) & ~found).sum()) if limit == 32 else "—",
                     f"{(found & data.delta.gt(EPS)).sum()} / {len(data) - (found & data.delta.abs().gt(EPS)).sum()} / "
                     f"{(found & data.delta.lt(-EPS)).sum()}"])
    table(lines, ["步数上限", "首换", "增益不足", "只接纳初选列", "可换但已有列更优", "得分胜 / 平 / 负"], rows)
    lines.extend(["", "可换但已有列更优指搜索中至少一次存在新列超过最弱候选的增益加门槛，"
                  "当步最高分仍为已有列，最终未交换。该项在完整路径上统计，与只接纳初选列可能重叠。", "",
                  "[逐组记录](wide.csv)", ""])
    (folder / "wide.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    with threadpool_limits(1):
        run(parser.parse_args().evidence)
