"""Stage 2: Evaluate upstream joint deletion (r=2) and downstream advance nomination (r=2 & r=3).

Reads ONLY the cached (256,) score vectors from Stage 1 (`v2/outputs/stage1/`):
  1. Prints & saves the 14-task Benchmark Health-Check Table (`health_check_tasks.csv`),
     partitioning tasks into Main Pool (N >= 350 and max_family delta_u >= 0.02) vs. Appendix Pool.
  2. Strictly locks all validation decisions & rational menus (`lock.json` + `lock.sha256`)
     BEFORE reading any external test score files.
  3. Evaluates Experiment 1 (Upstream r=2 across Linear, CART, LightGBM under Rv, Fixed, and
     Locked L = Delete + Choose, with 50,000 paired task-level bootstrap resamples).
  4. Evaluates Experiment 2 (Downstream r=2 nomination across Initial, Restricted, All, Mean,
     Center under Rv, Fixed, and L; Section 5 g >= c_I certificate trigger rate & conditional gain;
     Breast Cancer diagnostic profile; Supplement I target H; and zero-cost r=3 sequential extension).
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import numpy as np

from menus_and_eval import (
    ALL_NOMINATION_METHODS,
    ALL_UPSTREAM_RULES,
    CORE_NOMINATION_METHODS,
    CORE_UPSTREAM_RULES,
    NOMINATION_LABELS,
    RULE_LABELS,
    decompose_menus_exact,
    evaluate_r3_panel,
    evaluate_target_H,
    score_r2_nominees,
    select_r2_nominees,
    select_upstream_rules,
    share_curve_losses,
)
from protocol import DISPLAY_NAMES, FAMILIES

V2_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE1 = V2_DIR / "outputs" / "stage1"
DEFAULT_STAGE2 = V2_DIR / "outputs" / "stage2"
BOOTSTRAP_SEED = 819228
BOOTSTRAP_DRAWS = 50_000
EPS = 1e-12


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _sha256_bytes(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _bootstrap_paired_diff(
    diff_vec: np.ndarray, draws: np.ndarray
) -> dict[str, Any]:
    """50,000 paired task-level bootstrap summary of (ref - comparator) or (left - right)."""
    if len(diff_vec) == 1:
        val = float(diff_vec[0])
        return dict(
            diff=val,
            se=0.0,
            lo95=val,
            hi95=val,
            lo975=val,
            hi975=val,
            wins=int(val < -EPS),
            ties=int(abs(val) <= EPS),
            losses=int(val > EPS),
        )
    boot = diff_vec[draws].mean(axis=1)
    lb, lo, hi, ub = np.quantile(boot, [0.0125, 0.025, 0.975, 0.9875])
    return dict(
        diff=float(np.mean(diff_vec)),
        se=float(boot.std(ddof=1)),
        lo95=float(lo),
        hi95=float(hi),
        lo975=float(lb),
        hi975=float(ub),
        wins=int(np.sum(diff_vec < -EPS)),
        ties=int(np.sum(np.abs(diff_vec) <= EPS)),
        losses=int(np.sum(diff_vec > EPS)),
    )


def discover_panels(stage1_dir: Path) -> dict[str, list[int]]:
    val_dir = stage1_dir / "validation"
    if not val_dir.exists():
        raise FileNotFoundError(f"Missing Stage 1 validation directory: {val_dir}")
    by_task: dict[str, list[int]] = {}
    for p in sorted(val_dir.glob("*.json")):
        task_id, fold_str = p.stem.rsplit("-", 1)
        by_task.setdefault(task_id, []).append(int(fold_str))
    if not by_task:
        raise RuntimeError(f"No cached validation panels found in {val_dir}")
    for t in by_task:
        by_task[t] = sorted(by_task[t])
    return by_task


def phase1_lock_validation(
    stage1_dir: Path, stage2_dir: Path, task_folds: dict[str, list[int]]
) -> dict[str, Any]:
    """Read ONLY validation files and freeze all upstream/downstream decisions and rational menus."""
    decisions: dict[str, Any] = {}
    for task_id, folds in sorted(task_folds.items()):
        for fold_id in folds:
            stem = f"{task_id}-{fold_id}.json"
            v_path = stage1_dir / "validation" / stem
            v_bytes = v_path.read_bytes()
            v_sha = _sha256_bytes(v_bytes)
            val_obj = json.loads(v_bytes)
            assert (val_obj["task_id"], val_obj["fold_id"]) == (task_id, fold_id)

            fam_plans: dict[str, Any] = {}
            for family in FAMILIES:
                reg_plans: dict[str, Any] = {}
                for regime in ("pc", "random"):
                    va = val_obj["families"][family][regime]["first"]
                    vb = val_obj["families"][family][regime]["second"]
                    up = select_upstream_rules(va, vb, n=8, r=2)
                    nom = select_r2_nominees(
                        va, vb, up["risks"], singleton_risks=up["singleton"], n=8
                    )
                    reg_plans[regime] = {
                        "upstream": up,
                        "nomination_r2": nom,
                    }
                fam_plans[family] = reg_plans

            decisions[stem] = {
                "task_id": task_id,
                "fold_id": fold_id,
                "validation_sha256": v_sha,
                "meta": val_obj["meta"],
                "families": fam_plans,
            }

    stage2_dir.mkdir(parents=True, exist_ok=True)
    lock_bytes = (
        json.dumps(decisions, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    lock_sha = _sha256_bytes(lock_bytes)
    (stage2_dir / "lock.json").write_bytes(lock_bytes)
    (stage2_dir / "lock.sha256").write_text(lock_sha + "\n", encoding="ascii")
    print(
        f"Locked validation choices & menus across {len(decisions)} panels (SHA-256: {lock_sha[:16]}...)",
        flush=True,
    )
    return decisions


def build_health_check(
    stage1_dir: Path,
    stage2_dir: Path,
    task_folds: dict[str, list[int]],
    min_n: int,
    min_delta_u: float,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Build the 14-task Benchmark Health-Check Table and assign pools (`main`, `small_sample`, `all`)."""
    rows = []
    pools: dict[str, list[str]] = {"main": [], "small_sample": [], "low_signal": [], "all": []}

    for task_id, folds in sorted(task_folds.items()):
        metas, ext_summaries = [], []
        for f in folds:
            stem = f"{task_id}-{f}.json"
            v_obj = json.loads((stage1_dir / "validation" / stem).read_bytes())
            e_obj = json.loads((stage1_dir / "external" / stem).read_bytes())
            metas.append(v_obj["meta"])
            ext_summaries.append(e_obj["summary"])

        m0 = metas[0]
        tst_min = min(min(m["tst_pc_sizes"]) for m in metas)
        tst_max = max(max(m["tst_pc_sizes"]) for m in metas)
        g_min = min(m["group_stats"]["group_size_min"] for m in metas)
        g_max = max(m["group_stats"]["group_size_max"] for m in metas)
        g_mean = float(np.mean([m["group_stats"]["group_size_mean"] for m in metas]))
        cca_max = float(np.mean([m["group_stats"]["max_inter_group_cca"] for m in metas]))
        pw_max = float(
            np.mean([m["group_stats"]["max_cross_group_abs_corr"] for m in metas])
        )
        u_empty = float(np.mean([s["linear"]["u_empty_tst"] for s in ext_summaries]))

        f_cols: dict[str, float] = {}
        for fam in FAMILIES:
            f_cols[f"u_full_{fam}"] = float(
                np.mean([s[fam]["u_full_tst"] for s in ext_summaries])
            )
            f_cols[f"delta_u_{fam}"] = float(
                np.mean([s[fam]["delta_u_tst"] for s in ext_summaries])
            )
        max_du = max(f_cols[f"delta_u_{fam}"] for fam in FAMILIES)
        n_ok = m0["n_total"] >= min_n
        sig_ok = max_du >= min_delta_u

        pools["all"].append(task_id)
        if n_ok and sig_ok:
            pool_tag = "main"
            pools["main"].append(task_id)
        elif not n_ok:
            pool_tag = "small_sample"
            pools["small_sample"].append(task_id)
        else:
            pool_tag = "low_signal"
            pools["low_signal"].append(task_id)

        rows.append(
            {
                "task_id": task_id,
                "display_name": DISPLAY_NAMES.get(task_id, task_id),
                "task_type": m0["task_type"],
                "sampling": m0["sampling"],
                "n_total": m0["n_total"],
                "p_raw": m0["p_raw"],
                "p_varying": m0["p_varying"],
                "tst_cohort_min": tst_min,
                "tst_cohort_max": tst_max,
                "group_size_mean": round(g_mean, 2),
                "group_size_range": f"{g_min}--{g_max}" if g_min != g_max else str(g_min),
                "max_inter_group_cca": round(cca_max, 4),
                "max_cross_group_corr": round(pw_max, 4),
                "u_empty_tst": round(u_empty, 6),
                **{k: round(v, 6) for k, v in f_cols.items()},
                "max_delta_u": round(max_du, 6),
                "admitted_main": int(pool_tag == "main"),
                "pool": pool_tag,
                "n_folds": len(folds),
            }
        )

    rows.sort(key=lambda r: (-r["admitted_main"], r["n_total"], r["task_id"]))
    _write_csv(stage2_dir / "health_check_tasks.csv", rows)

    print("\n=== Stage 2 Benchmark Admission & Signal Health Check ===", flush=True)
    for r in rows:
        print(
            f"  {r['display_name']:<16} N={r['n_total']:>5} (tst_min={r['tst_cohort_min']:>3}) | "
            f"u_0={r['u_empty_tst']:.4f} | "
            f"Δu: Lin={r['delta_u_linear']:+.4f}, CART={r['delta_u_cart']:+.4f}, LGBM={r['delta_u_lgbm']:+.4f} "
            f"-> [{r['pool'].upper()}]",
            flush=True,
        )
    print(
        f"Main Pool ({len(pools['main'])} tasks): {pools['main']}\n"
        f"Small-Sample Appendix Pool ({len(pools['small_sample'])} tasks): {pools['small_sample']}\n"
        f"Low-Signal Appendix Pool ({len(pools['low_signal'])} tasks): {pools['low_signal']}\n",
        flush=True,
    )
    return rows, pools


def evaluate_all_panels(
    stage1_dir: Path,
    stage2_dir: Path,
    locked_decisions: dict[str, Any],
    pools: dict[str, list[str]],
) -> None:
    """Unlock test tables after verifying lock hash and compute all upstream & downstream metrics."""
    expected_lock = (stage2_dir / "lock.sha256").read_text(encoding="ascii").strip()
    actual_lock = _sha256_bytes((stage2_dir / "lock.json").read_bytes())
    if actual_lock != expected_lock:
        raise RuntimeError("Validation lock changed before external evaluation!")

    upstream_panel_rows: list[dict[str, Any]] = []
    cert_panel_rows: list[dict[str, Any]] = []
    nom_r2_panel_rows: list[dict[str, Any]] = []
    g_ci_panel_rows: list[dict[str, Any]] = []
    target_h_rows: list[dict[str, Any]] = []
    r3_panel_rows: list[dict[str, Any]] = []
    r3_mono_rows: list[dict[str, Any]] = []
    bc_lollipop_rows: list[dict[str, Any]] = []

    # Share curve accumulator: (pool, family, rule) -> list of task-mean 201-vectors
    share_by_task_fold: dict[tuple[str, int, str, str], np.ndarray] = {}

    for stem, dec in sorted(locked_decisions.items()):
        task_id = dec["task_id"]
        fold_id = dec["fold_id"]
        v_obj = json.loads((stage1_dir / "validation" / stem).read_bytes())
        e_obj = json.loads((stage1_dir / "external" / stem).read_bytes())
        if e_obj["validation_sha256"] != dec["validation_sha256"]:
            raise RuntimeError(f"Validation SHA-256 mismatch on {stem}")

        for family in FAMILIES:
            for regime in ("pc", "random"):
                va = v_obj["families"][family][regime]["first"]
                vb = v_obj["families"][family][regime]["second"]
                ta = e_obj["families"][family][regime]["first"]
                tb = e_obj["families"][family][regime]["second"]

                plan = dec["families"][family][regime]
                up = plan["upstream"]
                nom = plan["nomination_r2"]

                # 1. Exact rational evaluation & Delete/Choose decomposition
                by_mask, delta_inf = decompose_menus_exact(
                    va, vb, ta, tb, up["menus"], n=8, r=2
                )

                for rule in ALL_UPSTREAM_RULES:
                    picks = up["chosen"][rule]
                    upstream_panel_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "regime": regime,
                            "rule": rule,
                            "rule_label": RULE_LABELS[rule],
                            "L": float(fmean(by_mask[d]["policy"] for d in picks)),
                            "Delete": float(fmean(by_mask[d]["delete"] for d in picks)),
                            "Choose": float(fmean(by_mask[d]["choose"] for d in picks)),
                            "Rv": float(fmean(by_mask[d]["oracle"] for d in picks)),
                            "Fixed": float(fmean(by_mask[d]["fixed"] for d in picks)),
                            "Mid": float(fmean(by_mask[d]["mid"] for d in picks)),
                            "Validation": float(
                                fmean(by_mask[d]["validation"] for d in picks)
                            ),
                        }
                    )

                if regime == "pc":
                    cert = up["certificate"]
                    cert_panel_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "delta_inf": delta_inf,
                            **cert,
                        }
                    )

                    curves = share_curve_losses(
                        up["menus"],
                        up["chosen"],
                        ta,
                        tb,
                        rules=("segment", "joint", "banzhaf"),
                        n_points=201,
                    )
                    for r_key, vec in curves.items():
                        share_by_task_fold[(task_id, fold_id, family, r_key)] = vec

                # 2. Downstream r=2 advance nomination across Rv, Fixed, and L
                test_risk_matrices = {
                    "Rv": {d: row["oracle"] for d, row in by_mask.items()},
                    "Fixed": {d: row["fixed"] for d, row in by_mask.items()},
                    "L": {d: row["policy"] for d, row in by_mask.items()},
                }
                nom_scores = score_r2_nominees(
                    nom["nominees"], test_risk_matrices, n=8
                )
                for metric_key, m_scores in nom_scores.items():
                    nom_r2_panel_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "regime": regime,
                            "metric": metric_key,
                            **m_scores,
                            "all_minus_initial": m_scores["all"] - m_scores["initial"],
                            "restricted_minus_initial": m_scores["restricted"]
                            - m_scores["initial"],
                            "all_minus_restricted": m_scores["all"]
                            - m_scores["restricted"],
                            "all_minus_mean": m_scores["all"] - m_scores["mean"],
                            "all_minus_center": m_scores["all"] - m_scores["center"],
                        }
                    )

                if regime == "pc":
                    prof = nom["profile"]
                    g_ci_panel_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "I_size": len(prof["I_set"]),
                            "c_I": prof["c_I"],
                            "g": prof["g"] if np.isfinite(prof["g"]) else 1.0,
                            "g_finite": int(np.isfinite(prof["g"])),
                            "certified_g_ge_cI": prof["certified_g_ge_cI"],
                            "strict_g_lt_cI": prof["strict_g_lt_cI"],
                            "picked_outside_I": nom["picked_outside_I"],
                            "outside_mass": nom["outside_mass"],
                            "gain_all_vs_restr_Rv": nom_scores["Rv"]["all"]
                            - nom_scores["Rv"]["restricted"],
                            "gain_all_vs_restr_Fixed": nom_scores["Fixed"]["all"]
                            - nom_scores["Fixed"]["restricted"],
                            "gain_all_vs_restr_L": nom_scores["L"]["all"]
                            - nom_scores["L"]["restricted"],
                        }
                    )

                    # Save Breast Cancer fold 0 diagnostic profile for Figure 2 lollipop plot
                    if task_id == "breast_cancer" and fold_id == 0:
                        g_names = dec["meta"]["group_names"]
                        for g_idx in range(8):
                            bc_lollipop_rows.append(
                                {
                                    "family": family,
                                    "group": g_idx + 1,
                                    "lead_feature": g_names[g_idx][0],
                                    "all_features": " | ".join(g_names[g_idx]),
                                    "initial_cost": prof["p0"][g_idx],
                                    "conditional_cost": prof["p1"][g_idx],
                                    "worst_h": ",".join(
                                        str(h + 1) for h in prof["worst_h"][g_idx]
                                    ),
                                    "in_I": int(g_idx in prof["I_set"]),
                                    "c_I": prof["c_I"],
                                    "g": prof["g"],
                                }
                            )

                    # 3. Supplement I Target H (reference must also lose h)
                    th = evaluate_target_H(
                        va,
                        vb,
                        ta,
                        tb,
                        up["menus"],
                        nom["nominees"]["all"],
                        n=8,
                    )
                    target_h_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "changed_nominee_set": th["changed_nominee_set"],
                            "G_all_on_H_Rv": th["G_all_on_H_Rv"],
                            "H_all_on_H_Rv": th["H_all_on_H_Rv"],
                            "H_minus_G_Rv": th["H_minus_G_Rv"],
                            "G_all_on_H_L": th["G_all_on_H_L"],
                            "H_all_on_H_L": th["H_all_on_H_L"],
                            "H_minus_G_L": th["H_minus_G_L"],
                        }
                    )

                    # 4. Zero-fitting-cost r=3 sequential extension
                    r3_res = evaluate_r3_panel(va, vb, ta, tb, n=8)
                    vp3 = r3_res["val_profile"]
                    r3_mono_rows.append(
                        {
                            "task_id": task_id,
                            "fold_id": fold_id,
                            "family": family,
                            "mean_P0": float(fmean(vp3["c0"])),
                            "mean_P1": float(fmean(vp3["c1"])),
                            "mean_P2": float(fmean(vp3["c2"])),
                            "strict_jump_01_groups": vp3["strict_jump_01"],
                            "strict_jump_12_groups": vp3["strict_jump_12"],
                        }
                    )
                    for stage_tag, s_dict in (
                        ("k2_two_withdrawals", r3_res["scores_k2"]),
                        ("k1_one_withdrawal", r3_res["scores_k1"]),
                    ):
                        for metric_key, m_scores in s_dict.items():
                            r3_panel_rows.append(
                                {
                                    "task_id": task_id,
                                    "fold_id": fold_id,
                                    "family": family,
                                    "stage": stage_tag,
                                    "metric": metric_key,
                                    **m_scores,
                                }
                            )

    # Save panel-level tables
    _write_csv(stage2_dir / "exp1_upstream_panels.csv", upstream_panel_rows)
    _write_csv(stage2_dir / "exp1_certificates.csv", cert_panel_rows)
    _write_csv(stage2_dir / "exp2_nomination_r2_panels.csv", nom_r2_panel_rows)
    _write_csv(stage2_dir / "exp2_cert_g_ci_panels.csv", g_ci_panel_rows)
    _write_csv(stage2_dir / "exp2_target_H_panels.csv", target_h_rows)
    _write_csv(stage2_dir / "exp2_nomination_r3_panels.csv", r3_panel_rows)
    _write_csv(stage2_dir / "exp2_r3_monotonicity_panels.csv", r3_mono_rows)
    if bc_lollipop_rows:
        _write_csv(stage2_dir / "fig2_breast_cancer_profile.csv", bc_lollipop_rows)

    # Aggregate task-level means and 50,000 paired bootstrap summaries across active pools
    _summarize_upstream(stage2_dir, upstream_panel_rows, share_by_task_fold, pools)
    _summarize_nomination_r2(stage2_dir, nom_r2_panel_rows, g_ci_panel_rows, target_h_rows, pools)
    _summarize_nomination_r3(stage2_dir, r3_panel_rows, r3_mono_rows, pools)


def _summarize_upstream(
    stage2_dir: Path,
    panel_rows: list[dict[str, Any]],
    share_by_task_fold: dict[tuple[str, int, str, str], np.ndarray],
    pools: dict[str, list[str]],
) -> None:
    metrics = ("L", "Delete", "Choose", "Rv", "Fixed", "Mid", "Validation")
    all_tasks = sorted({r["task_id"] for r in panel_rows})

    task_rows: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for reg in ("pc", "random"):
            for t in all_tasks:
                for rule in ALL_UPSTREAM_RULES:
                    blk = [
                        r
                        for r in panel_rows
                        if (r["family"], r["regime"], r["task_id"], r["rule"])
                        == (fam, reg, t, rule)
                    ]
                    if not blk:
                        continue
                    task_rows.append(
                        {
                            "task_id": t,
                            "family": fam,
                            "regime": reg,
                            "rule": rule,
                            "rule_label": RULE_LABELS[rule],
                            "is_core8": int(rule in CORE_UPSTREAM_RULES),
                            **{k: float(fmean(x[k] for x in blk)) for k in metrics},
                        }
                    )
    _write_csv(stage2_dir / "exp1_upstream_tasks.csv", task_rows)

    summary_rows: list[dict[str, Any]] = []
    share_rows: list[dict[str, Any]] = []

    for pool_name, task_list in pools.items():
        if not task_list:
            continue
        t_sorted = sorted(task_list)
        n_tasks = len(t_sorted)
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, n_tasks, size=(BOOTSTRAP_DRAWS, n_tasks)
        )

        for fam in FAMILIES:
            # Share curves for PC regime
            shares = np.linspace(0.0, 1.0, 201)
            curve_means: dict[str, np.ndarray] = {}
            for r_key in ("segment", "joint", "banzhaf"):
                per_task_vecs = []
                for t in t_sorted:
                    f_vecs = [
                        vec
                        for (tk, _, fm, rk), vec in share_by_task_fold.items()
                        if (tk, fm, rk) == (t, fam, r_key)
                    ]
                    if f_vecs:
                        per_task_vecs.append(np.mean(f_vecs, axis=0))
                if per_task_vecs:
                    curve_means[r_key] = np.mean(per_task_vecs, axis=0)
            if len(curve_means) == 3:
                for idx_s, s_val in enumerate(shares):
                    share_rows.append(
                        {
                            "pool": pool_name,
                            "family": fam,
                            "share": round(float(s_val), 4),
                            "segment": float(curve_means["segment"][idx_s]),
                            "joint": float(curve_means["joint"][idx_s]),
                            "banzhaf": float(curve_means["banzhaf"][idx_s]),
                        }
                    )

            for reg in ("pc", "random"):
                by_rule = {
                    rule: {
                        r["task_id"]: r
                        for r in task_rows
                        if (r["family"], r["regime"], r["rule"]) == (fam, reg, rule)
                        and r["task_id"] in t_sorted
                    }
                    for rule in ALL_UPSTREAM_RULES
                }
                for rule in ALL_UPSTREAM_RULES:
                    for m_key in ("L", "Delete", "Choose", "Rv", "Fixed"):
                        vec = np.array([by_rule[rule][t][m_key] for t in t_sorted])
                        ref = np.array([by_rule["segment"][t][m_key] for t in t_sorted])
                        stats = _bootstrap_paired_diff(ref - vec, draws)
                        summary_rows.append(
                            {
                                "pool": pool_name,
                                "n_tasks": n_tasks,
                                "family": fam,
                                "regime": reg,
                                "metric": m_key,
                                "rule": rule,
                                "rule_label": RULE_LABELS[rule],
                                "is_core8": int(rule in CORE_UPSTREAM_RULES),
                                "mean": float(np.mean(vec)),
                                "median": float(np.median(vec)),
                                **stats,
                            }
                        )

    _write_csv(stage2_dir / "exp1_upstream_summary.csv", summary_rows)
    _write_csv(stage2_dir / "exp1_shares_201.csv", share_rows)


def _summarize_nomination_r2(
    stage2_dir: Path,
    nom_rows: list[dict[str, Any]],
    g_ci_rows: list[dict[str, Any]],
    target_h_rows: list[dict[str, Any]],
    pools: dict[str, list[str]],
) -> None:
    all_tasks = sorted({r["task_id"] for r in nom_rows})
    task_rows: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for reg in ("pc", "random"):
            for metric in ("Rv", "Fixed", "L"):
                for t in all_tasks:
                    blk = [
                        r
                        for r in nom_rows
                        if (r["family"], r["regime"], r["metric"], r["task_id"])
                        == (fam, reg, metric, t)
                    ]
                    if not blk:
                        continue
                    task_rows.append(
                        {
                            "task_id": t,
                            "family": fam,
                            "regime": reg,
                            "metric": metric,
                            **{
                                m: float(fmean(x[m] for x in blk))
                                for m in ALL_NOMINATION_METHODS
                            },
                        }
                    )
    _write_csv(stage2_dir / "exp2_nomination_r2_tasks.csv", task_rows)

    contrasts_pairs = (
        ("all", "initial"),
        ("restricted", "initial"),
        ("all", "restricted"),
        ("all", "mean"),
        ("all", "center"),
        ("restricted", "center"),
    )
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []

    for pool_name, task_list in pools.items():
        if not task_list:
            continue
        t_sorted = sorted(task_list)
        n_tasks = len(t_sorted)
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, n_tasks, size=(BOOTSTRAP_DRAWS, n_tasks)
        )

        for fam in FAMILIES:
            for reg in ("pc", "random"):
                for metric in ("Rv", "Fixed", "L"):
                    sub = {
                        r["task_id"]: r
                        for r in task_rows
                        if (r["family"], r["regime"], r["metric"]) == (fam, reg, metric)
                        and r["task_id"] in t_sorted
                    }
                    vecs = {
                        m: np.array([sub[t][m] for t in t_sorted])
                        for m in ALL_NOMINATION_METHODS
                    }
                    summary_rows.append(
                        {
                            "pool": pool_name,
                            "n_tasks": n_tasks,
                            "family": fam,
                            "regime": reg,
                            "metric": metric,
                            **{m: float(np.mean(vecs[m])) for m in ALL_NOMINATION_METHODS},
                        }
                    )
                    for left, right in contrasts_pairs:
                        st = _bootstrap_paired_diff(vecs[left] - vecs[right], draws)
                        contrast_rows.append(
                            {
                                "pool": pool_name,
                                "n_tasks": n_tasks,
                                "family": fam,
                                "regime": reg,
                                "metric": metric,
                                "left": left,
                                "right": right,
                                "left_label": NOMINATION_LABELS[left],
                                "right_label": NOMINATION_LABELS[right],
                                **st,
                            }
                        )

    _write_csv(stage2_dir / "exp2_nomination_r2_summary.csv", summary_rows)
    _write_csv(stage2_dir / "exp2_nomination_r2_contrasts.csv", contrast_rows)

    # Certificate g >= c_I summary & Target H summary by pool and family
    cert_sum: list[dict[str, Any]] = []
    th_sum: list[dict[str, Any]] = []
    for pool_name, task_list in pools.items():
        if not task_list:
            continue
        t_set = set(task_list)
        for fam in FAMILIES:
            c_blk = [
                r for r in g_ci_rows if r["family"] == fam and r["task_id"] in t_set
            ]
            lt_blk = [r for r in c_blk if r["strict_g_lt_cI"] == 1]
            cert_sum.append(
                {
                    "pool": pool_name,
                    "family": fam,
                    "n_panels": len(c_blk),
                    "certified_g_ge_cI_count": sum(
                        r["certified_g_ge_cI"] for r in c_blk
                    ),
                    "certified_g_ge_cI_rate": float(
                        fmean(r["certified_g_ge_cI"] for r in c_blk)
                    ),
                    "strict_g_lt_cI_count": len(lt_blk),
                    "picked_outside_I_count": sum(r["picked_outside_I"] for r in c_blk),
                    "cond_gain_Rv_on_g_lt_cI": float(
                        fmean(r["gain_all_vs_restr_Rv"] for r in lt_blk)
                    )
                    if lt_blk
                    else 0.0,
                    "cond_gain_Fixed_on_g_lt_cI": float(
                        fmean(r["gain_all_vs_restr_Fixed"] for r in lt_blk)
                    )
                    if lt_blk
                    else 0.0,
                    "cond_gain_L_on_g_lt_cI": float(
                        fmean(r["gain_all_vs_restr_L"] for r in lt_blk)
                    )
                    if lt_blk
                    else 0.0,
                }
            )

            h_blk = [
                r for r in target_h_rows if r["family"] == fam and r["task_id"] in t_set
            ]
            th_sum.append(
                {
                    "pool": pool_name,
                    "family": fam,
                    "n_panels": len(h_blk),
                    "changed_panels": sum(r["changed_nominee_set"] for r in h_blk),
                    "H_minus_G_Rv": float(fmean(r["H_minus_G_Rv"] for r in h_blk)),
                    "H_minus_G_L": float(fmean(r["H_minus_G_L"] for r in h_blk)),
                }
            )

    _write_csv(stage2_dir / "exp2_cert_g_ci_summary.csv", cert_sum)
    _write_csv(stage2_dir / "exp2_target_H_summary.csv", th_sum)


def _summarize_nomination_r3(
    stage2_dir: Path,
    r3_rows: list[dict[str, Any]],
    mono_rows: list[dict[str, Any]],
    pools: dict[str, list[str]],
) -> None:
    r3_sum: list[dict[str, Any]] = []
    mono_sum: list[dict[str, Any]] = []

    for pool_name, task_list in pools.items():
        if not task_list:
            continue
        t_sorted = sorted(task_list)
        t_set = set(t_sorted)

        for fam in FAMILIES:
            m_blk = [
                r for r in mono_rows if r["family"] == fam and r["task_id"] in t_set
            ]
            mono_sum.append(
                {
                    "pool": pool_name,
                    "family": fam,
                    "n_panels": len(m_blk),
                    "mean_P0": float(fmean(r["mean_P0"] for r in m_blk)),
                    "mean_P1": float(fmean(r["mean_P1"] for r in m_blk)),
                    "mean_P2": float(fmean(r["mean_P2"] for r in m_blk)),
                    "panels_with_jump_01": sum(
                        r["strict_jump_01_groups"] > 0 for r in m_blk
                    ),
                    "panels_with_jump_12": sum(
                        r["strict_jump_12_groups"] > 0 for r in m_blk
                    ),
                }
            )

            for stage_tag in ("k2_two_withdrawals", "k1_one_withdrawal"):
                methods = (
                    ("initial", "restricted", "all", "mean", "center", "step1_proxy")
                    if stage_tag == "k2_two_withdrawals"
                    else ("initial", "restricted", "all", "mean", "center")
                )
                for metric in ("Rv", "Fixed", "L"):
                    per_task = []
                    for t in t_sorted:
                        blk = [
                            r
                            for r in r3_rows
                            if (
                                r["family"],
                                r["stage"],
                                r["metric"],
                                r["task_id"],
                            )
                            == (fam, stage_tag, metric, t)
                        ]
                        if blk:
                            per_task.append(
                                {m: float(fmean(x[m] for x in blk)) for m in methods}
                            )
                    if per_task:
                        row = {
                            "pool": pool_name,
                            "n_tasks": len(per_task),
                            "family": fam,
                            "stage": stage_tag,
                            "metric": metric,
                            **{m: float(fmean(x[m] for x in per_task)) for m in methods},
                        }
                        if "step1_proxy" not in row:
                            row["step1_proxy"] = float("nan")
                        r3_sum.append(row)

    _write_csv(stage2_dir / "exp2_nomination_r3_summary.csv", r3_sum)
    _write_csv(stage2_dir / "exp2_r3_monotonicity_summary.csv", mono_sum)


def print_key_headlines(stage2_dir: Path) -> None:
    """Print concise console summary of Main Pool Table 1 & Table 2 headlines."""
    import pandas as pd

    up_path = stage2_dir / "exp1_upstream_summary.csv"
    nom_path = stage2_dir / "exp2_nomination_r2_summary.csv"
    cert_path = stage2_dir / "exp2_cert_g_ci_summary.csv"
    if not up_path.exists():
        return

    up = pd.read_csv(up_path)
    pool_choice = "main" if "main" in set(up["pool"]) else "all"
    print(f"\n=== Headline Preview: Experiment 1 Upstream (pool={pool_choice}, ×10^-3) ===")
    for fam in FAMILIES:
        sub = up[
            (up["pool"] == pool_choice)
            & (up["family"] == fam)
            & (up["regime"] == "pc")
            & (up["is_core8"] == 1)
        ]
        piv = sub.pivot(index="rule_label", columns="metric", values="mean") * 1000.0
        order = [RULE_LABELS[r] for r in CORE_UPSTREAM_RULES if RULE_LABELS[r] in piv.index]
        print(f"\n[{fam.upper()}]")
        print(piv.loc[order, ["Rv", "Fixed", "L", "Delete", "Choose"]].round(3).to_string())

    nom = pd.read_csv(nom_path)
    sub_n = nom[(nom["pool"] == pool_choice) & (nom["regime"] == "pc")].copy()
    for c in CORE_NOMINATION_METHODS:
        sub_n[c] = (sub_n[c] * 1000.0).round(3)
    print(f"\n=== Headline Preview: Experiment 2 Nomination r=2 (pool={pool_choice}, ×10^-3) ===")
    print(
        sub_n[["family", "metric", *CORE_NOMINATION_METHODS]].to_string(index=False)
    )

    cert = pd.read_csv(cert_path)
    print(f"\n=== Section 5 Certificate Trigger Rate (g >= c_I, pool={pool_choice}) ===")
    print(cert[cert["pool"] == pool_choice].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1", type=Path, default=DEFAULT_STAGE1)
    ap.add_argument("--out", type=Path, default=DEFAULT_STAGE2)
    ap.add_argument(
        "--min-n",
        type=int,
        default=350,
        help="Minimum total sample size for Main Benchmark Pool admission (default: 350).",
    )
    ap.add_argument(
        "--min-delta-u",
        type=float,
        default=0.02,
        help="Minimum full-model signal gain max_family(u_N - u_empty) for Main Pool (default: 0.02).",
    )
    args = ap.parse_args()

    t0 = perf_counter()
    task_folds = discover_panels(args.stage1)
    # Lock validation choices BEFORE reading external test files
    locked = phase1_lock_validation(args.stage1, args.out, task_folds)
    _, pools = build_health_check(
        args.stage1, args.out, task_folds, args.min_n, args.min_delta_u
    )
    evaluate_all_panels(args.stage1, args.out, locked, pools)
    print_key_headlines(args.out)
    print(
        f"\nStage 2 completed in {perf_counter() - t0:.2f}s. Results saved to {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
