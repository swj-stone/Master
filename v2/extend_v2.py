"""Supplement v2 score tables with non-overlapping analyses and verify the release.
From Icomp: ../venv/Scripts/python.exe -B v2/extend_v2.py [--smoke]
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import sys
from zipfile import ZipFile

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.stats import t as student

BASE = Path(__file__).resolve().parent
OLD = BASE.parent / "analysis"
sys.path.insert(0, str(BASE.parent / "code"))
import ref_risk
import review_quota
import review_transfer
from menus_and_eval import (
    ALL_NOMINATION_METHODS,
    ALL_UPSTREAM_RULES,
    EPS,
    evaluate_menus_fast,
)
from protocol import ALL_TASKS, FAMILIES, STATSMODELS_FOUR

KEY = ["task_id", "fold_id", "family", "regime"]
METRICS = {"L": "policy", "Fixed": "fixed", "Rv": "oracle"}


def read(p):
    return json.loads(p.read_bytes())


def filehash(p):
    return sha256(p.read_bytes()).hexdigest()


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=False)


def save(directory, name, records):
    pd.DataFrame(records).to_csv(
        directory / (name + ".csv"), index=False, lineterminator="\n"
    )


def locked_inputs(root, smoke):
    """Build supplemental choices from validation data only and save before scoring."""
    s1, s2, out = root / "stage1", root / "stage2", root / "extended"
    expected = (s2 / "lock.sha256").read_text().strip()
    assert expected == filehash(s2 / "lock.json")
    decisions = read(s2 / "lock.json")
    tasks = ("breast_cancer", "diabetes", "wine") if smoke else ALL_TASKS
    files = {f"{name}-{i}.json" for name in tasks for i in range(1 if smoke else 5)}
    assert (
        set(decisions) == files == {p.name for p in (s1 / "validation").glob("*.json")}
    )
    extra = {}
    for stem, dec in decisions.items():
        path = s1 / "validation" / stem
        assert dec["validation_sha256"] == filehash(path)
        v = read(path)
        assert v["meta"] == dec["meta"]
        for family in FAMILIES:
            for reg in ("pc", "random"):
                vs = v["families"][family][reg]
                a, b = (np.asarray(vs[k]) for k in ("first", "second"))
                assert a.shape == b.shape == (256,)
                assert (
                    np.isfinite([a, b]).all()
                    and np.min([a, b]) >= 0
                    and np.max([a, b]) <= 1
                )
                mid = ((a + b) / 2).tolist()
                info = dec["families"][family][reg]
                up, nom = info["upstream"], info["nomination_r2"]
                assert set(up["chosen"]) == set(ALL_UPSTREAM_RULES)
                assert set(nom["nominees"]) == set(ALL_NOMINATION_METHODS)
                prior = ref_risk.segment(a, b)
                assert len(prior["global"]) == 28
                for d, r in prior["global"].items():
                    close(r, up["risks"][str(d)])
                cost = ref_risk.costs(prior, "restricted")["p1"]
                h = [i for i, x in enumerate(cost) if x <= min(cost) + EPS]
                gc = ref_risk.costs(prior, "global")["p1"]
                close(gc, nom["profile"]["p1"])
                assert nom["nominees"]["all"] == [
                    i for i, x in enumerate(gc) if x <= min(gc) + EPS
                ]
                prof = nom["profile"]
                initial = prof["I_set"]
                assert (
                    min(gc[i] for i in initial) - min(gc)
                    <= max(0, prof["c_I"] - prof["g"]) + 2 * EPS
                )
                quota = {
                    str(alpha): review_quota.selection(mid, alpha)["pairs"]
                    for alpha in review_quota.ALPHAS
                }
                assert quota["0.95"] == up["chosen"]["minpi"]
                extra[f"{stem}/{family}/{reg}"] = dict(
                    quota=quota, h=h, v_gain=mid[-1] - mid[0]
                )
    payload = json.dumps(
        dict(original_lock=expected, choices=extra),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    target = out / "validation_choices.json"
    if target.exists() and target.read_bytes() != payload:
        # Stage 2 includes wall-clock timings in its lock. Repeating that stage
        # changes the hash even with identical data and choices.
        if read(target)["choices"] != json.loads(payload)["choices"]:
            raise RuntimeError(
                "Different validation choices. Use a fresh output folder for a new run."
            )
        tmp = target.with_suffix(".json.tmp")
        tmp.write_bytes(payload)
        tmp.replace(target)
    if not target.exists():
        target.write_bytes(payload)
    return decisions, extra


def evaluate(root, decisions, extra):
    s1, s2, out = root / "stage1", root / "stage2", root / "extended"
    up_rows = pd.read_csv(s2 / "exp1_upstream_panels.csv")
    nom_rows = pd.read_csv(s2 / "exp2_nomination_r2_panels.csv")
    uh = pd.read_csv(s2 / "exp2_target_H_panels.csv").set_index(KEY[:3])
    close(up_rows.L, up_rows.Delete + up_rows.Choose)
    assert (up_rows.Rv <= up_rows.L + 1e-10).all()
    assert (up_rows.Rv <= up_rows.Fixed + 1e-10).all()
    assert len(up_rows) == len(extra) * 11 and len(nom_rows) == len(extra) * 3
    up = up_rows.set_index(KEY + ["rule"])
    nom = nom_rows.set_index(KEY + ["metric"])
    assert uh.index.is_unique and up.index.is_unique and nom.index.is_unique
    qrows, hrows, trows, gains = [], [], [], []
    endpoint_rows = []
    for stem, dec in decisions.items():
        raw = read(s1 / "validation" / stem)
        e = read(s1 / "external" / stem)
        assert e["validation_sha256"] == dec["validation_sha256"]
        for family in FAMILIES:
            for regime in ("pc", "random"):
                key = (dec["task_id"], dec["fold_id"], family, regime)
                tag = dict(zip(KEY, key))
                aux = extra[f"{stem}/{family}/{regime}"]
                ext = e["families"][family][regime]
                a, b = (np.asarray(ext[k]) for k in ("first", "second"))
                assert a.shape == b.shape == (256,)
                assert (
                    np.isfinite([a, b]).all()
                    and np.min([a, b]) >= 0
                    and np.max([a, b]) <= 1
                )
                val = raw["families"][family][regime]
                delta = max(
                    np.max(abs(z - np.asarray(val[k])))
                    for k, z in zip(("first", "second"), (a, b))
                )
                if regime == "pc":
                    mx = e["summary"][family]
                    close(aux["v_gain"], mx["delta_u_val"])
                    close(0.5 * (a[-1] + b[-1] - a[0] - b[0]), mx["delta_u_tst"])
                    gains.append(
                        dict(
                            **tag,
                            n=dec["meta"]["n_total"],
                            val=aux["v_gain"],
                            test=mx["delta_u_tst"],
                        )
                    )
                plan = dec["families"][family][regime]
                act = plan["upstream"]
                ep = act["chosen"]["two_views"]
                opt = act["chosen"]["segment"]
                cert = act["certificate"]
                assert cert["changed_optimal"] == int(ep != opt)
                if cert["certified_panel"]:
                    assert set(ep).issubset(opt)
                val_gap = fmean(act["risks"][str(x)] for x in ep) - min(act["risks"].values())
                assert val_gap >= -EPS
                if cert["certified_panel"]:
                    assert val_gap <= 2 * EPS
                for label in METRICS:
                    gap = up.at[key + ("segment",), label] - up.at[key + ("two_views",), label]
                    if ep == opt:
                        close(gap, 0.)
                    endpoint_rows.append(dict(
                        **tag, metric=label, **cert, validation_regret=val_gap,
                        segment_minus_endpoints=gap, wins=int(gap < -EPS),
                        ties=int(abs(gap) <= EPS), losses=int(gap > EPS),
                    ))
                menus = act["menus"]
                gr = plan["nomination_r2"]["nominees"]
                scores = evaluate_menus_fast(menus, a, b)
                mid = {
                    int(d): [
                        [0, 1, next(m for n, den, m in reversed(steps) if 2 * n <= den)]
                    ]
                    for d, steps in menus.items()
                }
                tests = dict(
                    L=ref_risk.locked(menus, a, b),
                    Rv=ref_risk.segment(a, b),
                    Fixed=ref_risk.locked(mid, a, b),
                )
                for metric, col in METRICS.items():
                    ev = tests[metric]
                    close(
                        [scores[d][col] for d in ev["global"]],
                        list(ev["global"].values()),
                    )
                    for rule, picks in act["chosen"].items():
                        close(
                            fmean(scores[d][col] for d in picks),
                            up.at[key + (rule,), metric],
                        )
                    cg = ref_risk.costs(ev, "global")["p1"]
                    ch = ref_risk.costs(ev, "restricted")["p1"]
                    for r, picks in gr.items():
                        close(fmean(cg[i] for i in picks), nom.at[key + (metric,), r])
                    for label, costs in [("G", cg), ("H", ch)]:
                        by_g = fmean(costs[i] for i in gr["all"])
                        by_h = fmean(costs[i] for i in aux["h"])
                        changed = int(aux["h"] != gr["all"])
                        hrows.append(
                            dict(
                                **tag,
                                metric=metric,
                                target=label,
                                changed=changed,
                                G_all=by_g,
                                H_all=by_h,
                                H_minus_G=by_h - by_g,
                            )
                        )
                        if label == "H" and metric != "Fixed" and regime == "pc":
                            close(by_h - by_g, uh.at[key[:3], "H_minus_G_" + metric])
                            assert changed == uh.at[key[:3], "changed_nominee_set"]
                for alpha, picks in aux["quota"].items():
                    qrows.append(
                        dict(
                            **tag,
                            quota=float(alpha),
                            ties=len(picks),
                            all28=int(len(picks) == 28),
                            **{
                                m: fmean(scores[d][k] for d in picks)
                                for m, k in METRICS.items()
                            },
                        )
                    )
                val_r = {int(d): r for d, r in act["risks"].items()}
                test_r = tests["L"]["global"]
                omega = float(np.ptp([test_r[d] - val_r[d] for d in val_r]))
                W = review_transfer.W
                assert (
                    max(abs(test_r[d] - val_r[d]) for d in val_r)
                    <= 2 * W * delta + 1e-10
                )

                def cost(R):
                    return review_transfer.costs(
                        {
                            (i, j): R[(1 << i) | (1 << j)]
                            for i, j in review_transfer.PAIRS
                        },
                        8,
                    )

                cv, ct = cost(val_r), cost(test_r)
                assert max(abs(x - y) for x, y in zip(cv, ct)) <= omega + 1e-10
                dex = [
                    test_r[d] - min(test_r.values()) for d in act["chosen"]["segment"]
                ]
                nex = [ct[i] - min(ct) for i in gr["all"]]
                assert max(dex) <= omega + 1e-10 and max(nex) <= 2 * omega + 1e-10
                trows.append(
                    dict(
                        **tag,
                        delta=delta,
                        omega=omega,
                        deletion_excess=fmean(dex),
                        four_W_delta=4 * W * delta,
                        nomination_excess=fmean(nex),
                        two_omega=2 * omega,
                        eight_W_delta=8 * W * delta,
                    )
                )
    audit = pd.DataFrame(endpoint_rows)
    save(out, "endpoint_panels", audit)
    group = audit.groupby(["family", "regime", "metric"])
    ncols = ["changed_optimal", "certified_panel", "interior_raises",
             "total_actions", "wins", "ties", "losses"]
    agg = group[ncols].sum()
    agg["panels"] = group.size()
    for name in ["endpoints_ms", "segment_ms", "index_ms"]:
        agg["median_" + name] = group[name].median()
    for name in ["validation_regret", "segment_minus_endpoints"]:
        agg["mean_" + name] = group[name].mean()
    save(out, "endpoint_summary", agg.reset_index())
    for name, rows, by in [
        ("quota", qrows, ["quota"]),
        ("transfer", trows, []),
        ("cross_reference", hrows, ["target", "metric"]),
    ]:
        frame = pd.DataFrame(rows)
        save(out, name + "_panels", frame)
        keys = ["family", "regime"] + by
        avg = (
            frame.drop(columns=["fold_id"])
            .groupby(keys + ["task_id"])
            .mean(numeric_only=True)
        )
        save(out, name + "_summary", avg.groupby(level=keys).mean().reset_index())
    fold = pd.DataFrame(gains)
    table = (
        fold.groupby(["task_id", "family"])[["val", "test"]]
        .mean()
        .groupby(level=0)
        .max()
    )
    table["n"] = fold.groupby("task_id").n.first()
    for k in ["val", "test"]:
        table["admit_" + k] = (table.n >= 350) & (table[k] >= 0.02)
    health = pd.read_csv(s2 / "health_check_tasks.csv").set_index("task_id")
    assert (health.loc[table.index, "admitted_main"] == table.admit_test).all()
    save(out, "pool_sensitivity", table.reset_index())
    return table


def summarize(root, table, smoke):
    out, s2 = root / "extended", root / "stage2"
    up = pd.read_csv(s2 / "exp1_upstream_tasks.csv")
    nom = pd.read_csv(s2 / "exp2_nomination_r2_tasks.csv")
    desired = {
        "all": table.index,
        "main": table.index[table.admit_test],
        "validation_filter": table.index[table.admit_val],
    }
    arr = []
    for pool, names in desired.items():
        if len(names) == 0:
            continue
        ix = np.random.default_rng(819228).integers(
            0, len(names), size=(50000, len(names))
        )
        for family in FAMILIES:
            for regime in ("pc", "random"):
                u = up[(up.family == family) & (up.regime == regime)]
                m = nom[(nom.family == family) & (nom.regime == regime)]
                for metric in METRICS:
                    u1 = u.pivot(index="task_id", columns="rule", values=metric).loc[
                        names
                    ]
                    m1 = (
                        m[m.metric == metric]
                        .set_index("task_id")
                        .loc[names, list(ALL_NOMINATION_METHODS)]
                    )
                    for panel, ref, z in [
                        ("joint", "segment", u1),
                        ("nomination", "all", m1),
                    ]:
                        assert z.notna().all().all()
                        for k in z:
                            diff = (z[ref] - z[k]).to_numpy()
                            bs = diff[ix].mean(axis=1)
                            lo, hi = np.quantile(bs, [0.025, 0.975])
                            arr.append(
                                dict(
                                    pool=pool,
                                    n=len(names),
                                    family=family,
                                    regime=regime,
                                    metric=metric,
                                    panel=panel,
                                    method=k,
                                    mean=z[k].mean(),
                                    median=z[k].median(),
                                    reference=ref,
                                    diff=diff.mean(),
                                    lo95=lo,
                                    hi95=hi,
                                    wins=int((diff < -EPS).sum()),
                                    ties=int((abs(diff) <= EPS).sum()),
                                    losses=int((diff > EPS).sum()),
                                )
                            )
    combined = pd.DataFrame(arr)
    save(out, "comparison", combined)
    for panel, name, col in [
        ("joint", "exp1_upstream_summary", "rule"),
        ("nomination", "exp2_nomination_r2_contrasts", "right"),
    ]:
        x = pd.read_csv(s2 / (name + ".csv")).rename(columns={col: "method"})
        if panel == "nomination":
            x = x[x.left == "all"]
        x = x[x.pool.isin(["all", "main"]) & x.metric.isin(METRICS)]
        cols = ["pool", "family", "regime", "metric", "method"]
        check = combined[combined.panel == panel].merge(
            x, on=cols, validate="one_to_one"
        )
        assert len(check) == len(x)
        for c in ["diff", "lo95", "hi95"]:
            close(check[c + "_x"], check[c + "_y"])
    if smoke:
        return
    # Original risk tables are never merged into the new macro-averages.
    for sub in ("dispatch", "reference", "nomination", "review", "cohorts"):
        folder = OLD / sub
        for k, h in read(folder / "evidence.json").items():
            full = (folder if sub in ("dispatch", "cohorts") else OLD.parent) / k
            assert filehash(full) == h, full
    orig = pd.read_csv(OLD / "reference/study/scores.csv")
    orig = orig[(orig.target == "G") & (orig.study.isin(["original", "extra"]))]
    orig = orig.groupby(["task", "split", "metric"])[
        ["g_all", "initial", "g_tie", "g_mean", "center"]
    ].mean()
    prev = pd.read_csv(OLD / "dispatch/panel_tasks.csv").set_index(
        ["dataset", "regime", "method"]
    )
    # Explicitly check fold and group alignment in addition to matching task names.
    align = []
    ex = {
        (p["task"], p["fold"]): p
        for p in read(OLD / "nomination/tasks/validation.json")
    }
    for p in sorted((root / "stage1/validation").glob("*.json")):
        v = read(p)
        task, fold = v["task_id"], v["fold_id"]
        if task in STATSMODELS_FOUR:
            prev_folds = ex[task, fold]["folds"]
            prev_groups = ex[task, fold]["groups"]
        else:
            old_meta = read(OLD / "dispatch/meta" / p.name)
            prev_folds = old_meta["folds_sha256"]
            prev_groups = old_meta["groups"]
        align.append(
            dict(
                task_id=task,
                fold=fold,
                same_folds=int(prev_folds == v["meta"]["folds_sha256"]),
                same_groups=int(prev_groups == v["meta"]["group_names"]),
            )
        )
    save(out, "alignment", align)
    aligned = (
        pd.DataFrame(align).groupby("task_id")[["same_folds", "same_groups"]].min()
    )
    versions = []
    for t in table.index:
        if t == "credit_card_fraud":
            block = "fraud_changed_prevalence"
        elif not aligned.loc[t].all():
            block = "different_groups_or_splits"
        else:
            block = "additional" if t in STATSMODELS_FOUR else "original"
        for family in FAMILIES:
            for reg in ("pc", "random"):
                for metric, old_col in METRICS.items():
                    ids = dict(
                        task_id=t, block=block, family=family, regime=reg, metric=metric
                    )
                    if metric in ("L", "Rv"):
                        ref = orig.loc[(t, reg, metric)]
                        s = nom[
                            (nom.task_id == t)
                            & (nom.family == family)
                            & (nom.regime == reg)
                            & (nom.metric == metric)
                        ].iloc[0]
                        for a, b in [
                            ("all", "g_all"),
                            ("initial", "initial"),
                            ("mean", "g_mean"),
                            ("restricted", "g_tie"),
                            ("center", "center"),
                        ]:
                            versions.append(
                                dict(
                                    **ids,
                                    panel="nomination",
                                    method=a,
                                    old=ref[b],
                                    current=s[a],
                                )
                            )
                    if t not in STATSMODELS_FOUR:
                        u = up[
                            (up.task_id == t)
                            & (up.family == family)
                            & (up.regime == reg)
                        ]
                        for a in ALL_UPSTREAM_RULES:
                            x = prev.at[(t, reg, a), old_col]
                            versions.append(
                                dict(
                                    **ids,
                                    panel="joint",
                                    method=a,
                                    old=x,
                                    current=u[u.rule == a].iloc[0][metric],
                                )
                            )
    v = pd.DataFrame(versions)
    v["change"] = v.current - v.old
    save(out, "versions_by_task", v)
    keys = ["block", "family", "regime", "metric", "panel", "method"]
    save(
        out,
        "versions",
        v.groupby(keys)
        .agg(
            n=("task_id", "nunique"),
            old=("old", "mean"),
            current=("current", "mean"),
            change=("change", "mean"),
        )
        .reset_index(),
    )


def simulations(root, smoke):
    folder = root / "stage3"
    manifest = read(folder / "manifest.json")
    assert len(manifest) == 6
    for k, v in manifest.items():
        assert filehash(folder / k) == v
    expected = 6 if smoke else 500
    contrasts = []
    for label, groups in [("simA", 12), ("simB", 3)]:
        data = pd.read_csv(folder / (label + "_seeds.csv"))
        assert len(data) == groups * 3 * expected
        assert set(data.seed) == set(range(900000, 900000 + expected))
        assert not data.duplicated(["family", "rho", "metric", "seed"]).any()
        alt = pd.read_csv(folder / (label + "_contrasts.csv"))
        assert len(alt) == groups * 3 * 5
        for r in alt.itertuples():
            d = data[
                (data.rho == r.rho)
                & (data.family == r.family)
                & (data.metric == r.metric)
            ]
            assert len(d) == expected
            x = d[r.left] - d[r.right]
            rad = student.ppf(0.975, expected - 1) * x.sem()
            close([r.delta, r.low, r.high], [x.mean(), x.mean() - rad, x.mean() + rad])
        if label == "simA":
            prior_path = root / "extended" / "simA_reference_seeds.csv"
            if prior_path.exists():
                prior = pd.read_csv(prior_path)
                assert len(prior) == 2 * len(data)
                check = data.merge(
                    prior[prior.target == "G"],
                    on=["seed", "rho", "metric"],
                    validate="one_to_one",
                )
                assert len(check) == len(data)
                close(check["all"], check.G_all)
                print("Matched G vs H replay with", len(check), "original seed costs.")
            for metric in METRICS:
                z = data[data.metric == metric].copy()
                z["D"] = z["all"] - z.initial
                m = z.pivot(index="seed", columns="rho", values="D")
                x = m[0.95] - m[0.0]
                rad = student.ppf(0.975, expected - 1) * x.sem()
                contrasts.append(
                    dict(
                        metric=metric,
                        n=expected,
                        independent=m[0.0].mean(),
                        rho095=m[0.95].mean(),
                        paired_change=x.mean(),
                        low=x.mean() - rad,
                        high=x.mean() + rad,
                    )
                )
    save(root / "extended", "simA_paired_change", contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    root = BASE / "outputs"
    if smoke:
        root = root / "smoke"
    out = root / "extended"
    out.mkdir(exist_ok=True)
    decisions, extra = locked_inputs(root, smoke)
    print("Verified validation choices for", len(extra), "panels.", flush=True)
    if not smoke and (root / "v2_results_for_paper.zip").exists():
        with ZipFile(root / "v2_results_for_paper.zip") as z:
            names = {p.relative_to(root).as_posix() for k in
                     ("stage1", "stage2", "stage3", "paper_assets")
                     for p in (root / k).rglob("*") if p.is_file()}
            assert len(z.namelist()) == len(names) and set(z.namelist()) == names
            for f in names:
                assert z.read(f) == (root / f).read_bytes(), f
            print("Matched all", len(names), "files in the result archive.")
    table = evaluate(root, decisions, extra)
    print(
        "All three test risks checked, with quota, reference and transfer analyses.",
        flush=True,
    )
    summarize(root, table, smoke)
    simulations(root, smoke)
    files = {
        p.name: filehash(p)
        for p in sorted(out.iterdir())
        if p.suffix in (".csv", ".json") and p.name != "manifest.json"
    }
    (out / "manifest.json").write_text(
        json.dumps(files, indent=2) + "\n", encoding="utf8"
    )
    print(
        "Verified task averages, contrasts and paired seed results. Output:",
        out,
        flush=True,
    )


if __name__ == "__main__":
    main()
