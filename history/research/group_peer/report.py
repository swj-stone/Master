"""Validate and summarize all 24 arms of the V16 group-deletion experiment."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from research.triage_peer import report as previous
from research.triage_peer.report import (
    BY_DATA, CLOCKS, EPS, KEYS, LARGE, META, REDUCED, SAME, TOLERANCES, WIDE,
    base_groups, compare_support, eligible, paired, table, time_ratio, wtl,
)

ARCHIVE = Path(previous.__file__).parent / "evidence" / "paired.csv"
ARCHIVE_SHA = "7eb060e950af747d2732cb91dd7d9ffde4c44b65ed6b771b63fbe09f499ce54a"
MATCHED = {"marginal_v16": "marginal_v15", "F_v16": "F_v15", "random_v16": "random_v15"}
METHODS = {"v16": "Single-peer V16", **previous.METHODS, "marginal_v16": "边际（V16 宽度）",
           "F_v16": "F（V16 宽度）", "random_v16": "随机（V16 宽度）"}
COUNTS = (*previous.COUNTS, "offered", "checked", "n_group")
PRIMARY = ("v8", "v15", *MATCHED, "marginal_own", "full")
TRIM = ("all/without-isolet", "all/without-isolet/without-cornell_polarity")
SECTORS = {**previous.SECTORS, "main/cohort/original": "原来 69 组", TRIM[0]: "去掉 ISOLET",
           TRIM[1]: "再去掉 Cornell Polarity", "offered": "V15 建议缩宽", "checked": "执行整组评估",
           "restored": "比 V15 多保留列", "same-v15": "与 V15 同列集"}
QUALITY = ["k", "cols_sha", "score", "pred_sha", "decision_sha"]


def load_arms(path):
    """Check inputs and results against V15, retaining only the new measurements."""
    raw = ARCHIVE.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Changed V15 archive")
    prior = previous.load_arms(ARCHIVE)
    data = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    arms = {name: g.set_index("case_id").sort_index() for name, g in data.groupby("arm")}
    if set(arms) != set(METHODS) or data.duplicated(["case_id", "arm"]).any():
        raise ValueError("Expected exactly one row per method and case")
    if not (np.isfinite(data.score) & data.k.between(1, data.p) & data.k.mod(1).eq(0)).all():
        raise ValueError("Invalid score or width")
    if data[["case_id", *QUALITY]].drop_duplicates().duplicated(["case_id", "cols_sha"]).any():
        raise ValueError("Same support produced different predictions, scores or widths")
    for i in (1, 2):
        start, end = data[f"select_ms{i}"], data[f"total_ms{i}"]
        if not (np.isfinite(end) & end.gt(0) & start.between(0, end)).all():
            raise ValueError("Invalid timing")
    v, wide, narrow = arms["v16"], arms["v8"], arms["v15"]
    for name, a in arms.items():
        if not a[KEYS].equals(prior["v8"][KEYS]):
            raise ValueError(f"Unpaired inputs for {name}")
        if name in prior and not a[QUALITY].equals(prior[name][QUALITY]):
            raise ValueError(f"Changed selection or prediction for {name}")
        if name in MATCHED:
            if not a.k.equals(v.k):
                raise ValueError(f"Width mismatch for {name}")
            for other in (MATCHED[name], previous.MATCHED[MATCHED[name]]):
                b = arms[other]
                same = a.k.eq(b.k)
                if not a.loc[same, QUALITY].equals(b.loc[same, QUALITY]):
                    raise ValueError(f"{name} and {other} disagree at the same width")
        a["select_ms"] = (a.select_ms1 + a.select_ms2) / 2
        a["total_ms"] = (a.total_ms1 + a.total_ms2) / 2
        a["joint"] = eligible(a, arms["full"]) & time_ratio(a, arms["full"]).lt(1)
    for field in COUNTS:
        x = pd.to_numeric(v[field], errors="raise")
        if not (x.ge(0) & x.mod(1).eq(0)).all():
            raise ValueError(f"Invalid V16 counter {field}")
        v[field] = x.astype(int)
        if field in previous.COUNTS and field != "deleted" and not x.eq(prior["v15"][field]).all():
            raise ValueError(f"Changed V15 decision for {field}")
    if not (v.offered.eq(wide.k-narrow.k) & v.deleted.eq(wide.k-v.k) & v.deleted.le(v.offered)
            & v.checked.le(1) & v.checked.le(v.offered)
            & v.n_group.le(v.checked*(v.n_train-384).clip(lower=0, upper=384))
            & v.k.eq(narrow.k).eq(v.cols_sha.eq(narrow.cols_sha))
            & (v.accepted+v.deleted).gt(0).eq(v.cols_sha.ne(wide.cols_sha))).all():
        raise ValueError("Invalid V16 group size, row count or support change")
    return {k: arms[k] for k in METHODS}


def groups(arms):
    v = arms["v16"]
    for scope, ids in base_groups(arms["full"]):
        if "/dataset/" not in scope and len(ids):
            yield scope, ids
    reg = v.task.eq("regression")
    changed = v.cols_sha.ne(arms["v8"].cols_sha)
    reduced = v.deleted.gt(0)
    restored = v.offered.gt(v.deleted)
    for label, keep in (("classification", ~reg), ("regression", reg), ("changed-v8", changed),
                        ("same-v8", ~changed), (REDUCED, reduced), (SAME, ~reduced),
                        ("replaced-only", ~reduced & changed), ("offered", v.offered.gt(0)),
                        ("checked", v.checked.gt(0)), ("restored", restored), ("same-v15", ~restored)):
        if keep.any():
            yield label, v.index[keep]


def counters(a, suffix=""):
    return dict(**previous.counters(a, suffix), offered=a["offered"+suffix].sum(),
                checked=a["checked"+suffix].sum(), n_group=a["n_group"+suffix].sum(),
                restored=(a["offered"+suffix]-a["deleted"+suffix]).sum())


def summarize(arms):
    methods, pairs = [], []
    for scope, ids in groups(arms):
        v, full = arms["v16"].loc[ids], arms["full"].loc[ids]
        for name, rows in arms.items():
            a = rows.loc[ids]
            ratio, ok = time_ratio(a, full), eligible(a, full)
            saved = (full.score-a.score)[a.k.lt(a.p) & ratio.lt(1)]
            methods.append(dict(scope=scope, method=name, comparator="full",
                                sum_select_ms=a.select_ms.sum(), sum_total_ms=a.total_ms.sum(),
                                reduced_score_ok=ok.sum(), balanced=a.joint.groupby(a.dataset).mean().mean(),
                                **(counters(a) if name=="v16" else {}),
                                **{f"sum_{key}": a[key].sum() for key in CLOCKS},
                                **{f"joint_loss_{t}": saved.le(t+EPS).sum() for t in TOLERANCES},
                                **{f"joint_save_{p}": (ok & ratio.lt(1-p/100)).sum() for p in (5,10,20)},
                                **paired(a, full, full)))
            if name != "v16":
                pairs.append(dict(scope=scope, method="v16", comparator=name,
                                  **compare_support(v, a), **paired(v, a, full)))
    return pd.DataFrame(methods), pd.DataFrame(pairs)


def changes(arms):
    v = arms["v16"]
    out = dict(v[META + ["n_train","n_test"]].items())
    for name, a in arms.items():
        for col in ("k", "score", "joint", "select_ms", "total_ms") + (COUNTS if name=="v16" else ()):
            out[f"{col}_{name}"] = a[col]
        if name != "v16":
            suffix = f"v16_vs_{name}"
            out[f"changed_{suffix}"] = v.cols_sha.ne(a.cols_sha)
            out[f"score_delta_{suffix}"] = v.score - a.score
            out[f"selection_ratio_{suffix}"] = v.select_ms / a.select_ms.replace(0, np.nan)
            out[f"time_ratio_{suffix}"] = v.total_ms / a.total_ms
            out[f"faster_{suffix}"] = time_ratio(v, a).lt(1)
            out[f"slower_{suffix}"] = time_ratio(a, v).lt(1)
    out["restored_v16"] = v.offered-v.deleted
    out["action"] = np.select([v.offered.eq(0), v.deleted.eq(0), v.deleted.eq(v.offered)],
                              ["未提议缩宽", "全部恢复", "按原方案缩宽"], default="部分恢复")
    return pd.DataFrame(out)


def details(delta, by_metric=False):
    if by_metric:
        delta = delta.assign(metric=delta.metric.replace({"r2":"R2", "balanced_accuracy":"BA"}))
    keys = ["metric"] if by_metric else BY_DATA
    for key, g in delta.groupby(keys):
        if not isinstance(key, tuple):
            key = (key,)
        counts = counters(g, "_v16")
        for name in METHODS:
            if name=="v16":
                continue
            d = g["score_delta_v16_vs_"+name]
            total = g.total_ms_v16-g["total_ms_"+name]
            select = g.select_ms_v16-g["select_ms_"+name]
            yield dict(zip(keys, key), comparator=name, n=len(g), **counts,
                       changed=g["changed_v16_vs_"+name].sum(),
                       v16_k=g.k_v16.mean(), other_k=g["k_"+name].mean(),
                       v16_score=g.score_v16.mean(), other_score=g["score_"+name].mean(),
                       score_delta=d.mean(), median_delta=d.median(),
                       wins=d.gt(EPS).sum(), ties=d.abs().le(EPS).sum(), losses=d.lt(-EPS).sum(),
                       v16_joint=g.joint_v16.sum(), other_joint=g["joint_"+name].sum(),
                       faster=g["faster_v16_vs_"+name].sum(), slower=g["slower_v16_vs_"+name].sum(),
                       v16_select_ms=g.select_ms_v16.sum(), other_select_ms=g["select_ms_"+name].sum(),
                       v16_total_ms=g.total_ms_v16.sum(), other_total_ms=g["total_ms_"+name].sum(),
                       mean_select_delta_ms=select.mean(), median_select_delta_ms=select.median(),
                       mean_total_delta_ms=total.mean(), median_total_delta_ms=total.median(),
                       median_time_ratio=g["time_ratio_v16_vs_"+name].median())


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
            diff = by_name.rsub(by_name.v16, axis=0)
            bootstrap = np.einsum("ij,jk->ik", weights, diff.to_numpy()) / n
            low, high = np.quantile(bootstrap, [.025, .975], axis=0)
            remaining = by_name.sum() - by_name
            tied = remaining.ge(remaining.max(axis=1) - EPS, axis=0)
            for j, name in enumerate(hits):
                yield dict(scope=scope, minimum_saving=saving, method=name, cases=len(ids),
                           datasets=n, joint=int(hits[name].sum()), balanced=by_name[name].mean(),
                           v16_minus_other=diff[name].mean(), low=low[j], high=high[j],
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
        table(lines, ["方法", f"达标 / {n}", "名称等权", "等权 V16 减该方法（百分点）", f"去一后最高 / {d}"], (
            [METHODS[r.method], r.joint, f"{r.balanced:.1%}",
             "—" if r.method == "v16" else f"{100*r.v16_minus_other:+.2f} ({100*r.low:+.2f}, {100*r.high:+.2f})",
             r.best_after_omitting_one] for r in order.itertuples()))
    return "\n".join([*lines, "[排序数据](ranking.csv)", ""])


def speed_checks(arms):
    """Separate comparisons to full from direct speed/quality comparisons at comparable K."""
    rows = []
    for scope, ids in groups(arms):
        if scope not in ("all", WIDE, LARGE, REDUCED, SAME, "classification", "regression",
                         "extra", "offered", "checked", "restored", *TRIM):
            continue
        v = arms["v16"].loc[ids]
        for name in METHODS:
            if name == "v16":
                continue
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
                             faster_any_width=max_ratio.lt(1).sum(),
                             within_02_any_width=(max_ratio.lt(1) & loss.le(.02+EPS)).sum(),
                             saved_ms=(a.total_ms-v.total_ms).sum()))
    return pd.DataFrame(rows)


def control_comparisons(arms):
    """Separate repeated measurements of identical operations from width changes."""
    for new, mid in MATCHED.items():
        for other in (mid, previous.MATCHED[mid]):
            same = arms[new].k.eq(arms[other].k)
            for repeated, mask in ((True, same), (False, ~same)):
                if not mask.any():
                    continue
                a, b = arms[new].loc[mask], arms[other].loc[mask]
                ratio = a.total_ms/b.total_ms
                dev = (ratio-1).abs()
                yield [METHODS[new], METHODS[other], "同宽" if repeated else "异宽", len(a),
                       wtl(a.score-b.score), f"{ratio.median():.3f}", f"{dev.median():.2%}",
                       f"{dev.quantile(.9):.2%}", time_ratio(a, b).lt(1).sum(), time_ratio(b, a).lt(1).sum(),
                       a.joint.ne(b.joint).sum(), f"{(a.total_ms-b.total_ms).sum():+.2f}"]


def group_outcomes(d):
    for scope, part in (("all", d), (WIDE, d[d.p.gt(2048)]), (LARGE, d[d.n_train.ge(5000)])):
        for (checked, action), g in part.groupby(["checked_v16", "action"]):
            yield [SECTORS[scope], "是" if checked else "否", action, len(g), g.offered_v16.sum(),
                   g.deleted_v16.sum(), wtl(g.score_delta_v16_vs_v8), wtl(g.score_delta_v16_vs_v15),
                   *(g["joint_"+a].sum() for a in ("v8", "v15", "v16")),
                   *(f"{(g[k+'_v16']-g[k+'_'+a]).sum():+.2f}"
                     for k in ("select_ms", "total_ms") for a in ("v8", "v15"))]


def gap(arms):
    """How much of the realized V8-to-V15 time saving and quality gap remains?"""
    for scope, ids in groups(arms):
        if scope not in ("all", "main", "extra", WIDE, LARGE, "classification", "regression",
                         "offered", "checked", "restored", *TRIM):
            continue
        base, old, v = (arms[k].loc[ids] for k in ("v8", "v15", "v16"))
        old_loss, loss = base.score-old.score, base.score-v.score
        was_bad = old_loss.ge(.02-EPS)
        now_bad = loss.ge(.02-EPS)
        saved = (base.total_ms-v.total_ms).sum()
        possible = (base.total_ms-old.total_ms).sum()
        yield dict(scope=scope, n=len(ids), old_losses=was_bad.sum(), remaining_losses=now_bad.sum(),
                   rescued=(was_bad & ~now_bad).sum(), introduced=(~was_bad & now_bad).sum(),
                   v15_saved_ms=possible, v16_saved_ms=saved,
                   saved_fraction=saved/possible if possible > 0 else np.nan,
                   v16_match_both=(v.k.lt(v.p) & loss.le(.02+EPS) & time_ratio(v, old).le(1)).sum())


def markdown(methods, pairs, delta, metrics, direct, recovery, arms):
    lines = ["# Single-peer V16 配对实验", "",
             "主实验 405 组，补充实验 21 组。部分配置共享样本。V6 指未校正版。"
             "边际、F、随机各设三种宽度，分别直接获得 V8、V15 或 V16 的列数，按方法和宽度单独计时。"
             "随机子集按配置和宽度固定。自主边际法自行选宽。同宽时核对同一基线的列集、预测和得分一致。", "",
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
    lines.extend(["## V8 的得分与 V15 的耗时", "",
                  "大幅降分指相对 V8 下降至少 0.02。恢复指 V15 有大幅降分、V16 低于该损失幅度，"
                  "新增指 V16 有大幅降分、V15 没有。省时是 V8 总计减对应方法总计。"
                  "保留比例为 V16 省时除以 V15 省时，V15 未省时则不计算，分母很小时结果易波动。"
                  "最后一列需 V16 删列、相对 V8 最多下降 0.02 且两轮均不慢于 V15，不限制与 V15 的列数关系。"
                  "高维、大样本和按决策分组可重叠。", ""])
    table(lines, ["范围","组数","V15 大幅降分","V16 大幅降分","恢复","新增","V15 省时 ms","V16 省时 ms",
                  "省时保留比例","保分且不慢于 V15"], (
        [SECTORS[r.scope], r.n, r.old_losses, r.remaining_losses, r.rescued, r.introduced,
         f"{r.v15_saved_ms:+.2f}", f"{r.v16_saved_ms:+.2f}",
         f"{r.saved_fraction:.1%}" if np.isfinite(r.saved_fraction) else "—", r.v16_match_both]
        for r in recovery.itertuples()))
    lines.extend(["## 整组评估与恢复列数", "",
                  "提议删除量等于 V8 列数减 V15 列数，最终删除量等于 V8 列数减 V16 列数。"
                  "全部恢复只指保留列数恢复到 V8，仍可能换入新列。前三个达标数均用全特征作对照。"
                  "最后四列给出 V16 减对应方法的合计耗时，单位为毫秒。", ""])
    table(lines, ["范围","执行评估","操作","组数","提议删除量","最终删除量","对 V8 胜 / 平 / 负","对 V15 胜 / 平 / 负",
                  "V8 达标","V15 达标","V16 达标","选列差 V8","选列差 V15","总计差 V8","总计差 V15"],
          group_outcomes(delta))
    lines.extend(["## 同一基线的重复计时与列数变化", "",
                  "同宽行的两套计时使用完全相同的列和预测结果，达标不一致仅来自计时差异。"
                  "异宽行包含列数和列集变化。比值取前者总耗时除以后者，偏差取比值与 1 的绝对差。"
                  "更快、更慢均指两轮方向一致。时间差为前者减后者。", ""])
    table(lines, ["方法","对照","列数","组数","得分胜 / 平 / 负","总耗时比","偏差中位数","偏差第 90 百分位",
                  "更快","更慢","达标不一致","总耗时差 ms"], control_comparisons(arms))
    lines.extend(["## 直接相对于各方法的时间和得分", "",
                  "每行单独使用该方法作参照。可比指 V16 实际删列且列数不超过该方法。"
                  "快和慢要求两轮方向一致，均仅统计可比组。允许损失的三列还要求 V16 两轮均快。"
                  "倒数第二列要求 V16 对该方法快且最多下降 0.02，同时对全特征满足三项。"
                  "节省总毫秒数按该行范围的所有配置求和，负数表示多用时间。", ""])
    table(lines, ["范围", "对照", "组数", "可比", "快", "慢", "不降分", "损失 ≤0.005",
                  "损失 ≤0.02", "损失 ≤0.02 且省时 >10%", "同时达标", "节省 ms"], (
        [SECTORS[r.scope], METHODS[r.comparator], r.n, r.comparable, r.faster, r.slower, r.no_loss,
         r.within_005, r.within_02, r.robust, r.joint_both, f"{r.saved_ms:+.2f}"]
        for r in direct.itertuples() if r.scope=="all" or r.comparator in ("v8","v15","marginal_v16")))
    lines.extend(["[直接比较明细](direct.csv) · [精度与时间保留](recovery.csv)", "", "## 不同规模与选列决策", "",
                  "列集与列数分组按 V16 相对 V8 的变化划分。缩宽包含同时换列的情形，"
                  "同宽包含列集相同的配置。列集相同时得分已核对一致，达标差异只来自计时。"
                  "各方法的总计包含选列。详见[完整统计](methods.csv)。", ""])
    table(lines, ["范围","组数","方法","保留比例","选列合计 s","总计 s","删列且保分","三项达标","达标且省时 >10%"], (
        [SECTORS[r.scope], r.n, METHODS[r.method], f"{r.median_retained:.1%}",
         f"{r.sum_select_ms/1000:.4f}", f"{r.sum_total_ms/1000:.4f}",
         r.reduced_score_ok, r.joint_full, r.joint_save_10]
        for r in methods.itertuples() if r.scope in SECTORS and r.scope!="all"
        and r.method in ("v16", *PRIMARY)))
    lines.extend(["## V16 相对各对照的差异", "",
                  "分子为 V16。两轮方向一致才统计更快或更慢。仅一方达标仍相对全特征判断。"
                  "所有方法的分组比较见[配对统计](comparison.csv)。", ""])
    table(lines, ["范围","对照","同列数","同列集","得分胜 / 平 / 负","升 / 降至少 0.02","更快","更慢",
                  "分高且更快","选列比","总耗时比","仅 V16 / 仅对照达标"], (
        [SECTORS[r.scope], METHODS[r.comparator], r.same_k, r.same_support,
         f"{r.score_wins} / {r.score_ties} / {r.score_losses}", f"{r.gain_002} / {r.loss_002}",
         r.faster, r.slower_both, r.higher_faster, f"{r.median_selection_ratio:.3f}" if r.comparator!="full" else "—",
         f"{r.median_time_ratio:.3f}", f"{r.joint_method_only} / {r.joint_other_only}"]
        for r in pairs.itertuples() if r.scope=="all" or (r.scope in SECTORS and r.comparator in PRIMARY)))
    lines.extend(["## 各指标的精度和时间", "",
                  "R2 与 r2、BA 与 balanced_accuracy 合并。按个人或批次等聚合的指标分别保留。"
                  "得分差和耗时差为 V16 减对照，逐配置等权。", ""])
    table(lines, ["指标","组数","对照","胜 / 平 / 负","得分平均差","得分中位差","选列中位差 ms",
                  "总耗时平均差 ms","总耗时中位差 ms","V16 达标","对照达标"], (
        [r.metric, r.n, METHODS[r.comparator], f"{r.wins} / {r.ties} / {r.losses}",
         f"{r.score_delta:+.5f}", f"{r.median_delta:+.5f}", f"{r.median_select_delta_ms:+.4f}",
         f"{r.mean_total_delta_ms:+.4f}", f"{r.median_total_delta_ms:+.4f}",
         r.v16_joint, r.other_joint if r.comparator!="full" else "—"]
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
    table(lines, ["来源","数据集","指标","组数","V16 列数","V15 列数","V8 列数","V16","全特征",
                  "对 V8 差","对 V15 差","对 V16 同宽边际差","胜 / 平 / 负","总耗时比"], (
        [f"{panel}/{cohort}", name, metric, len(g), f"{g.k_v16.mean():.1f}", f"{g.k_v15.mean():.1f}", f"{g.k_v8.mean():.1f}",
         f"{g.score_v16.mean():.5f}", f"{g.score_full.mean():.5f}",
         *(f"{g['score_delta_v16_vs_'+b].mean():+.5f}" for b in ("v8","v15","marginal_v16")),
         wtl(g.score_delta_v16_vs_v8), f"{g.time_ratio_v16_vs_v8.median():.3f}"]
        for (panel, cohort, name, metric), g in delta.groupby(BY_DATA)))
    lines.extend(["[配对记录](paired.csv) · [计时明细](raw-timings.csv.gz) · [实验协议](protocol.json)", ""])
    return "\n".join(lines)


def run(folder):
    arms = load_arms(folder/"paired.csv")
    methods, pairs = summarize(arms)
    delta = changes(arms)
    metrics = pd.DataFrame(details(delta, by_metric=True))
    ranks = pd.DataFrame(rankings(arms))
    direct, recovery = speed_checks(arms), pd.DataFrame(gap(arms))
    for name, frame in (("methods",methods), ("comparison",pairs), ("ranking",ranks),
                        ("metrics",metrics), ("direct",direct), ("recovery",recovery), ("datasets",pd.DataFrame(details(delta)))):
        frame.to_csv(folder/f"{name}.csv", index=False)
    delta.to_csv(folder/"changes.csv")
    (folder/"summary.md").write_text(markdown(methods, pairs, delta, metrics, direct, recovery, arms), encoding="utf8")
    (folder/"ranking.md").write_text(ranking_text(ranks), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
