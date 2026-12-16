"""Audit the 426 paired V15 runs against historical and V15-width controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.joint_peer import report as previous
from research.joint_peer.report import (
    BY_DATA, CLOCKS, EPS, KEYS, LARGE, META, TOLERANCES, WIDE, compare_support,
    eligible, paired, table, time_ratio, wtl,
)
from research.press_peer.report import groups as base_groups


ARCHIVE = Path(previous.__file__).parent / "evidence" / "paired.csv"
MATCHED = {"marginal_v15": "marginal_fixed", "F_v15": "F_v3", "random_v15": "random_v3"}
METHODS = {
    "v15": "Single-peer V15", **previous.METHODS,
    "marginal_fixed": "边际（V8 宽度）", "F_v3": "F（V8 宽度）", "random_v3": "随机（V8 宽度）",
    "marginal_v15": "边际（V15 宽度）", "F_v15": "F（V15 宽度）", "random_v15": "随机（V15 宽度）",
}
COUNTS = ("screened", "expanded", "proposed", "accepted", "deleted", "n_validation", "lambda_id")
PRIMARY = ("v8", "v14", "unadjusted", *MATCHED, "marginal_own", "full")
REDUCED, SAME = "reduced-width", "same-width"
SECTORS = {**previous.SECTORS, REDUCED: "比 V8 少选列", SAME: "与 V8 同宽",
           "replaced-only": "与 V8 同宽但列集不同"}


def load_arms(path):
    """Pair by exact inputs. Validate all 16 archived controls using scores, not old clocks."""
    old = previous.load_arms(ARCHIVE)
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: g.set_index("case_id").sort_index() for name, g in data.groupby("arm")}
    if set(arms)!=set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected one row per method and configuration")
    if not (np.isfinite(data.score) & data.k.between(1, data.p) & data.k.mod(1).eq(0)).all():
        raise ValueError("Invalid score or support size")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid timing")
    v, base, full = arms["v15"], arms["v8"], arms["full"]
    fixed = ["k", "cols_sha", "score", "pred_sha", "decision_sha"]
    for name, a in arms.items():
        if not a[KEYS].equals(old["v8"][KEYS]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name in old and not a[fixed].equals(old[name][fixed]):
            raise ValueError(f"Changed selections or predictions for {name}")
        if name in MATCHED:
            if not a.k.equals(v.k):
                raise ValueError(f"Width mismatch for {name}")
            same = v.k.eq(base.k)
            if not a.loc[same, fixed].equals(arms[MATCHED[name]].loc[same, fixed]):
                raise ValueError(f"Different results at equal width for {name}")
        a["select_ms"] = (a.select_ms1 + a.select_ms2) / 2
        a["total_ms"] = (a.total_ms1 + a.total_ms2) / 2
        a["joint"] = eligible(a, full) & time_ratio(a, full).lt(1)
    # Identical column sets must give identical outputs under all methods.
    by_support = data[["case_id", *fixed]].drop_duplicates()
    if by_support.duplicated(["case_id","cols_sha"]).any():
        raise ValueError("Identical supports with different results")
    for field in COUNTS:
        x = pd.to_numeric(v[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V15 counter {field}")
        v[field] = x.astype(int)
    validation = (v.n_train-384).clip(upper=384)
    if not ((v.screened+v.expanded).le(1) & v.proposed.le(8*v.expanded)
            & v.accepted.le(v.proposed) & v.accepted.le(np.minimum(v.k, v.p-base.k))
            & v.deleted.eq(base.k-v.k) & v.lambda_id.le(3)
            & (v.n_validation.eq(0) | v.n_validation.eq(validation))
            & (v.accepted+v.deleted).gt(0).eq(v.cols_sha.ne(base.cols_sha))).all():
        raise ValueError("Inconsistent V15 counts, changes or widths relative to V8")
    return {name: arms[name] for name in METHODS}


def groups(arms):
    v = arms["v15"]
    yield from base_groups(arms["full"])
    reg = v.task.eq("regression")
    reduced = v.k.lt(arms["v8"].k)
    changed = v.cols_sha.ne(arms["v8"].cols_sha)
    for label, mask in (("classification", ~reg), ("regression", reg),
                        ("changed-v8", changed), ("same-v8", ~changed),
                        (REDUCED, reduced), (SAME, ~reduced), ("replaced-only", ~reduced & changed)):
        if mask.any():
            yield label, v.index[mask]


def counters(a, suffix=""):
    result = {k: a[k+suffix].sum() for k in COUNTS if k!="lambda_id"}
    result.update({f"lambda_{i}": a["lambda_id"+suffix].eq(i).sum() for i in range(4)})
    return result


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in groups(arms):
        if "/dataset/" in scope or not len(ids):
            continue
        v, full = arms["v15"].loc[ids], arms["full"].loc[ids]
        for name, rows in arms.items():
            a = rows.loc[ids]
            ratio, ok = time_ratio(a, full), eligible(a, full)
            saved = (full.score-a.score)[a.k.lt(a.p) & ratio.lt(1)]
            methods.append(dict(scope=scope, method=name, comparator="full",
                                sum_select_ms=a.select_ms.sum(), sum_total_ms=a.total_ms.sum(),
                                reduced_score_ok=ok.sum(), balanced=a.joint.groupby(a.dataset).mean().mean(),
                                **(counters(a) if name=="v15" else {}),
                                **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_loss_{t}": saved.le(t+EPS).sum() for t in TOLERANCES},
                                **{f"joint_save_{p}": (ok & ratio.lt(1-p/100)).sum() for p in (5,10,20)},
                                **paired(a, full, full)))
            if name != "v15":
                pairs.append(dict(scope=scope, method="v15", comparator=name,
                                  **compare_support(v, a), **paired(v, a, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    v = arms["v15"]
    out = dict(v[META + ["n_train","n_test"]].items())
    for name, a in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name=="v15" else ()):
            out[f"{col}_{name}"] = a[col]
        if name != "v15":
            suffix = f"v15_vs_{name}"
            out[f"changed_{suffix}"] = v.cols_sha.ne(a.cols_sha)
            out[f"score_delta_{suffix}"] = v.score - a.score
            out[f"selection_ratio_{suffix}"] = v.select_ms / a.select_ms.replace(0, np.nan)
            out[f"time_ratio_{suffix}"] = v.total_ms / a.total_ms
            out[f"faster_{suffix}"] = time_ratio(v, a).lt(1)
            out[f"slower_{suffix}"] = time_ratio(a, v).lt(1)
    out["route"] = np.select([v.screened.eq(1), v.expanded.eq(1)], ["投影前跳过","启动投影"], default="其余")
    out["action"] = np.select([(v.deleted>0) & (v.accepted>0), v.deleted>0, v.accepted>0],
                              ["缩宽并换列","仅缩宽","等宽换列"], default="沿用 V8")
    for new, old in MATCHED.items():
        out["faster_when_narrower_"+new] = time_ratio(arms[new], arms[old]).lt(1) & v.deleted.gt(0)
    return pd.DataFrame(out)


def details(delta, by_metric=False):
    if by_metric:
        delta = delta.assign(metric=delta.metric.replace({"r2":"R2", "balanced_accuracy":"BA"}))
    keys = ["metric"] if by_metric else BY_DATA
    for key, g in delta.groupby(keys):
        if not isinstance(key, tuple):
            key = (key,)
        counts = counters(g, "_v15")
        for name in METHODS:
            if name=="v15":
                continue
            d = g["score_delta_v15_vs_"+name]
            total = g.total_ms_v15-g["total_ms_"+name]
            select = g.select_ms_v15-g["select_ms_"+name]
            yield dict(zip(keys, key), comparator=name, n=len(g), **counts,
                       changed=g["changed_v15_vs_"+name].sum(),
                       v15_k=g.k_v15.mean(), other_k=g["k_"+name].mean(),
                       v15_score=g.score_v15.mean(), other_score=g["score_"+name].mean(),
                       score_delta=d.mean(), median_delta=d.median(),
                       wins=d.gt(EPS).sum(), ties=d.abs().le(EPS).sum(), losses=d.lt(-EPS).sum(),
                       v15_joint=g.joint_v15.sum(), other_joint=g["joint_"+name].sum(),
                       faster=g["faster_v15_vs_"+name].sum(), slower=g["slower_v15_vs_"+name].sum(),
                       v15_select_ms=g.select_ms_v15.sum(), other_select_ms=g["select_ms_"+name].sum(),
                       v15_total_ms=g.total_ms_v15.sum(), other_total_ms=g["total_ms_"+name].sum(),
                       mean_select_delta_ms=select.mean(), median_select_delta_ms=select.median(),
                       mean_total_delta_ms=total.mean(), median_total_delta_ms=total.median(),
                       median_time_ratio=g["time_ratio_v15_vs_"+name].median())

def rankings(arms):
    """Paired, name-weighted bootstrap. All methods share the same resampled names."""
    for scope, ids in groups(arms):
        if scope not in ("all", "extra", WIDE, LARGE, "classification", "regression", REDUCED, SAME):
            continue
        full = arms["full"].loc[ids]
        n = full.dataset.nunique()
        if n < 2:
            continue
        weights = np.random.default_rng(867932).multinomial(n, np.full(n, 1/n), size=10000)
        others = {k: a.loc[ids] for k, a in arms.items() if k != "full"}
        for saving in (0, .10):
            hits = pd.DataFrame({k: eligible(a, full) & time_ratio(a, full).lt(1-saving)
                                 for k, a in others.items()})
            by_name = hits.groupby(full.dataset, sort=True).mean()
            diff = by_name.rsub(by_name.v15, axis=0)
            bootstrap = np.einsum("ij,jk->ik", weights, diff.to_numpy()) / n
            low, high = np.quantile(bootstrap, [.025, .975], axis=0)
            remaining = by_name.sum() - by_name
            tied = remaining.ge(remaining.max(axis=1) - EPS, axis=0)
            for j, name in enumerate(hits):
                yield dict(scope=scope, minimum_saving=saving, method=name, cases=len(ids),
                           datasets=n, joint=int(hits[name].sum()), balanced=by_name[name].mean(),
                           v15_minus_other=diff[name].mean(), low=low[j], high=high[j],
                           best_after_omitting_one=int(tied[name].sum()))


def ranking_text(ranks):
    lines = ["# 达标率对计权和省时要求的敏感性", "",
             "按配置达标数排序，同数时按名称等权达标率排序。名称等权先求每个数据集名称下的达标比例，"
             "再对名称取平均。每次去掉一个名称及其所有配置，最后一列统计其余名称等权时排名第一的次数，含并列。", "",
             "括号内为按名称配对重抽样 10,000 次的差值第 2.5 和 97.5 百分位。不同名称可能源自相同数据。"
             "区间只反映数据构成变化，未涵盖计时波动和多方法比较的影响。", ""]
    for (scope, saving), g in ranks.groupby(["scope", "minimum_saving"], sort=False):
        lines.extend([f"## {SECTORS[scope]}，两轮均省时超过 {saving:.0%}", ""])
        n, d = g.cases.iloc[0], g.datasets.iloc[0]
        order = g.sort_values(["joint", "balanced"], ascending=False)
        table(lines, ["方法", f"达标 / {n}", "名称等权", "等权 V15 减该方法（百分点）", f"去一后最高 / {d}"], (
            [METHODS[r.method], r.joint, f"{r.balanced:.1%}",
             "—" if r.method == "v15" else f"{100*r.v15_minus_other:+.2f} ({100*r.low:+.2f}, {100*r.high:+.2f})",
             r.best_after_omitting_one] for r in order.itertuples()))
    return "\n".join([*lines, "[排序数据](ranking.csv)", ""])


def activity(delta):
    for scope, part in (("all", delta), (WIDE, delta[delta.p.gt(2048)]),
                        (LARGE, delta[delta.n_train.ge(5000)])):
        for route, g in part.groupby(["route","action"]):
            yield [SECTORS[scope], *route, len(g), g.proposed_v15.sum(), g.accepted_v15.sum(),
                   g.deleted_v15.sum(), wtl(g.score_delta_v15_vs_v8), wtl(g.score_delta_v15_vs_v14),
                   g.joint_v15.sum(), g.joint_v8.sum(), f"{(g.select_ms_v15-g.select_ms_v8).sum():+.3f}",
                   f"{(g.total_ms_v15-g.total_ms_v8).sum():+.3f}"]


def width_controls(g):
    for new, old in MATCHED.items():
        score = g["score_"+new] - g["score_"+old]
        ratio = g["total_ms_"+new] / g["total_ms_"+old]
        yield [METHODS[new], wtl(score), g["joint_"+new].sum(), g["joint_"+old].sum(),
               g["faster_when_narrower_"+new].sum(), f"{ratio.median():.3f}",
               f"{(g['select_ms_'+new]-g['select_ms_'+old]).sum():+.3f}",
               f"{(g['total_ms_'+new]-g['total_ms_'+old]).sum():+.3f}"]


def speed_checks(arms):
    """Separate comparisons to full from direct speed/quality comparisons at comparable K."""
    rows, repeats = [], []
    for scope, ids in groups(arms):
        if scope not in ("all", WIDE, LARGE, REDUCED, SAME, "classification", "regression",
                         "all/without-isolet", "all/without-isolet/without-cornell_polarity"):
            continue
        v = arms["v15"].loc[ids]
        for name in PRIMARY:
            a = arms[name].loc[ids]
            max_ratio = time_ratio(v, a)
            comparable = v.k.lt(v.p) & v.k.le(a.k)
            # Both rounds must improve. Retaining the entire input always fails.
            faster = comparable & max_ratio.lt(1)
            loss = a.score-v.score
            rows.append(dict(scope=scope, comparator=name, n=len(ids), comparable=comparable.sum(),
                             faster=faster.sum(), slower=(comparable & time_ratio(a, v).lt(1)).sum(),
                             no_loss=(faster & loss.le(EPS)).sum(),
                             within_005=(faster & loss.le(.005+EPS)).sum(),
                             within_02=(faster & loss.le(.02+EPS)).sum(),
                             robust=(comparable & max_ratio.lt(.90) & loss.le(.02+EPS)).sum(),
                             joint_both=(faster & v.joint & loss.le(.02+EPS)).sum(),
                             saved_ms=(a.total_ms-v.total_ms).sum()))
    same = arms["v15"].k.eq(arms["v8"].k)
    for new, old in MATCHED.items():
        a, b = arms[new].loc[same], arms[old].loc[same]
        d = (a.total_ms/b.total_ms-1).abs()
        repeats.append([METHODS[new], len(a), f"{d.median():.2%}", f"{d.quantile(.90):.2%}",
                        time_ratio(a,b).lt(1).sum(), time_ratio(b,a).lt(1).sum(),
                        (time_ratio(a,b).lt(.90) | time_ratio(b,a).lt(.90)).sum(),
                        a.joint.ne(b.joint).sum()])
    return pd.DataFrame(rows), repeats


def markdown(methods, pairs, delta, metrics, direct, repeats):
    lines = ["# Single-peer V15 配对实验", "",
             "主实验 405 组，补充实验 21 组。部分配置共享样本。V6 指未校正版。"
             "边际、F、随机各设两种宽度，分别直接获得 V8 或 V15 的列数，按方法和宽度单独计时。"
             "随机子集按配置和宽度固定。自主边际法自行选宽。同宽时核对两套对照列集和得分一致。", "",
             "每轮预热后计时三次，第二轮反转顺序。总耗时含选列、取列、预处理、训练和预测。"
             "每轮取中位数，再取两轮均值。合计按每个配置执行一次求和。保留比例与耗时比取配置中位数。", "",
             "三项达标须实际删列、得分相对全特征下降至多 0.02 个原始指标单位、两轮均快于全特征。"
             "名称等权先按数据集名称分组求达标率，再对各名称取平均。"
             "高维与大样本等分组有重叠。得分差绝对值至多 10⁻¹² 计平。", "",
             "[重抽样与排名](ranking.md) · [数据集明细](datasets.csv) · [各指标明细](metrics.csv) · [逐组变化](changes.csv)", ""]
    totals = methods.set_index(["scope","method"])
    rows = methods[methods.scope.eq("all")]
    lines.extend(["## 全部 426 组", ""])
    table(lines, ["方法","保留比例","选列合计 s","总计 s","总耗时比","删列且保分",
                  "三项达标","名称等权","达标且省时 >10%","主实验达标","补充达标"], (
        [METHODS[r.method], f"{r.median_retained:.1%}", f"{r.sum_select_ms/1000:.4f}",
         f"{r.sum_total_ms/1000:.4f}", f"{r.median_time_ratio:.3f}",
         r.reduced_score_ok, r.joint_full, f"{r.balanced:.1%}", r.joint_save_10,
         *(totals.loc[(key,r.method),"joint_full"] for key in ("main","extra"))]
        for r in rows.itertuples()))
    small = delta[delta.deleted_v15.gt(0)]
    if len(small):
        lines.extend(["## 同一基线改变列数时的表现", "",
                      f"仅列出 V15 比 V8 少选列的 {len(small)} 组。平均列数从 {small.k_v8.mean():.1f} "
                      f"降至 {small.k_v15.mean():.1f}。每行只比较同一基线在两种列数下的结果。"
                      "胜平负、耗时比及两轮更快均以较宽版本为对照。时间差为较窄版本减较宽版本的合计。", ""])
        table(lines, ["基线","得分胜 / 平 / 负","窄版达标","宽版达标","两轮更快","耗时比中位数",
                      "选列差 ms","总耗时差 ms"], width_controls(small))
    lines.extend(["## 同一方法重复计时", "",
                  "只取两套列数相等的配置。此时各基线在两个位置运行完全相同的选列与预测，"
                  "使用相同训练和测试输入。下表给出两次独立计时之比相对 1 的绝对偏差。"
                  "两轮均快、均慢均以标记 V15 宽度的计时为分子。"
                  "最后一列统计仅计时差异就能改变三项判定的组数。", ""])
    table(lines, ["对照","组数","偏差中位数","偏差第 90 百分位","两轮均快","两轮均慢",
                  "任一方两轮均快 >10%","达标判定不一致"], repeats)
    lines.extend(["## 直接相对于各方法的时间和得分", "",
                  "每行单独使用该方法作参照。可比指 V15 实际删列且列数不超过该方法。"
                  "快和慢要求两轮方向一致，均仅统计可比组。允许损失的三列还要求 V15 两轮均快。"
                  "倒数第二列要求 V15 对该方法快且最多下降 0.02，同时对全特征满足三项。"
                  "节省总毫秒数按该行范围的所有配置求和，负数表示多用时间。", ""])
    titles = {**SECTORS, "all/without-isolet": "去掉 ISOLET",
              "all/without-isolet/without-cornell_polarity": "再去掉 Cornell Polarity"}
    table(lines, ["范围", "对照", "组数", "可比", "快", "慢", "不降分", "损失 ≤0.005",
                  "损失 ≤0.02", "损失 ≤0.02 且省时 >10%", "同时达标", "节省 ms"], (
        [titles[r.scope], METHODS[r.comparator], r.n, r.comparable, r.faster, r.slower, r.no_loss,
         r.within_005, r.within_02, r.robust, r.joint_both, f"{r.saved_ms:+.2f}"]
        for r in direct.itertuples() if r.scope=="all" or r.comparator in ("v8","v14","marginal_v15")))
    lines.extend(["[直接比较明细](direct.csv)", "", "## 不同规模与选列决策", "",
                  "列集与列数分组按 V15 相对 V8 的变化划分。缩宽包含同时换列的情形，"
                  "同宽包含列集相同的配置。列集相同时得分已核对一致，达标差异只来自计时。"
                  "各方法的总计包含选列。详见[完整统计](methods.csv)。", ""])
    table(lines, ["范围","组数","方法","保留比例","选列合计 s","总计 s","删列且保分","三项达标","达标且省时 >10%"], (
        [SECTORS[r.scope], r.n, METHODS[r.method], f"{r.median_retained:.1%}",
         f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
         r.reduced_score_ok, r.joint_full, r.joint_save_10]
        for r in methods.itertuples() if r.scope in SECTORS and r.scope!="all"
        and r.method in ("v15", *PRIMARY)))
    lines.extend(["## V15 相对各对照的差异", "",
                  "分子为 V15。两轮方向一致才统计更快或更慢。仅一方达标仍相对全特征判断。"
                  "所有方法的分组比较见[配对统计](comparison.csv)。", ""])
    table(lines, ["范围","对照","同列数","同列集","得分胜 / 平 / 负","升 / 降至少 0.02","更快","更慢",
                  "分高且更快","选列比","总耗时比","仅 V15 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.comparator], r.same_k, r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator!="full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope=="all" or (r.scope in SECTORS and r.comparator in PRIMARY)))
    lines.extend(["## 投影和换列", "",
                  "换入指 V8 未保留而 V15 选入的列。列数减少量等于 V8 与 V15 的列数之差。"
                  "最后两列为 V15 减 V8 的逐配置时间差之和。", ""])
    table(lines, ["范围","搜索","操作","组数","提案","换入","列数减少量","对 V8 胜 / 平 / 负","对 V14 胜 / 平 / 负",
                  "V15 达标","V8 达标","选列差 ms","总耗时差 ms"], activity(delta))
    lines.extend(["## 各指标的精度和时间", "",
                  "R2 与 r2、BA 与 balanced_accuracy 合并。按个人或批次等聚合的指标分别保留。"
                  "得分差和耗时差为 V15 减对照，逐配置等权。", ""])
    table(lines, ["指标","组数","对照","胜 / 平 / 负","得分平均差","得分中位差","选列中位差 ms",
                  "总耗时平均差 ms","总耗时中位差 ms","V15 达标","对照达标"], (
        [r.metric, r.n, METHODS[r.comparator], f"{r.wins} / {r.ties} / {r.losses}",
         f"{r.score_delta:+.5f}", f"{r.median_delta:+.5f}", f"{r.median_select_delta_ms:+.4f}",
         f"{r.mean_total_delta_ms:+.4f}", f"{r.median_total_delta_ms:+.4f}",
         r.v15_joint, r.other_joint if r.comparator!="full" else "—"]
        for r in metrics.itertuples() if r.comparator in PRIMARY))

    lines.extend(["## 改变得分损失上限", "", "各列为相对全特征的得分原值损失上限。仍需删列且两轮均更快。", ""])
    table(lines, ["方法", *(f"{t:g}" if np.isfinite(t) else "不限" for t in TOLERANCES)], (
        [METHODS[row.method], *(row[f"joint_loss_{t}"] for t in TOLERANCES)]
        for _, row in rows[rows.method.ne("full")].iterrows()))
    trimmed = ("all/without-isolet","all/without-isolet/without-cornell_polarity")
    lines.extend(["## 分轮计时与大任务影响", "",
                  "前两列为每轮合计，后两列为移除指定数据集后的两轮平均合计，单位为秒。", ""])
    table(lines, ["方法","第一轮","第二轮","去除 ISOLET","再去除 Cornell Polarity"], (
        [METHODS[r.method], f"{r.sum_total_ms1/1000:.4f}", f"{r.sum_total_ms2/1000:.4f}",
         *(f"{totals.loc[(scope, r.method), 'sum_total_ms']/1000:.4f}" for scope in trimmed)]
        for r in rows.itertuples()))

    lines.extend(["## 数据集与指标", "",
                  "列数、得分及其差异按配置平均，包含未变动的配置。耗时比与胜平负以 V8 为对照。"
                  "[逐数据集明细](datasets.csv)另列各对照的选列与总耗时差的均值和中位数。", ""])
    table(lines, ["来源","数据集","指标","组数","V15 列数","V8 列数","V15","全特征",
                  "对 V8 差","对 V14 差","对 V15 同宽边际差","胜 / 平 / 负","总耗时比"], (
        [f"{panel}/{cohort}", name, metric, len(g), f"{g.k_v15.mean():.1f}", f"{g.k_v8.mean():.1f}",
         f"{g.score_v15.mean():.5f}", f"{g.score_full.mean():.5f}",
         *(f"{g['score_delta_v15_vs_'+b].mean():+.5f}" for b in ("v8","v14","marginal_v15")),
         wtl(g.score_delta_v15_vs_v8), f"{g.time_ratio_v15_vs_v8.median():.3f}"]
        for (panel, cohort, name, metric), g in delta.groupby(BY_DATA)))
    lines.extend(["[配对记录](paired.csv) · [计时明细](raw-timings.csv.gz) · [实验协议](protocol.json)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    metrics = pd.DataFrame(details(delta, by_metric=True))
    ranks = pd.DataFrame(rankings(arms))
    direct, repeats = speed_checks(arms)
    for name, frame in (("methods",methods), ("comparison",pairs), ("ranking",ranks),
                        ("metrics",metrics), ("direct",direct), ("datasets",pd.DataFrame(details(delta)))):
        frame.to_csv(folder/f"{name}.csv", index=False)
    delta.to_csv(folder/"changes.csv")
    (folder/"summary.md").write_text(markdown(methods, pairs, delta, metrics, direct, repeats), encoding="utf8")
    (folder/"ranking.md").write_text(ranking_text(ranks), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
