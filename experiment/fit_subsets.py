"""Stage 1: Build and cache 2^8 = 256 subset utility tables across Linear, CART, and LightGBM.

Features:
  - Strictly locks cross-model row splits, standardization, response variance, PC1 median cut
    (+ matched Random control), and 8 correlation-bisected feature groups per (task, fold).
  - Outer multi-process parallelism across (task_id, fold_id) with inner BLAS/OpenMP/LightGBM
    threads fixed to 1 (`n_jobs=1`, `threadpool_limits(1)`).
  - Atomic per-panel checkpointing (`validation/{task}-{fold}.json` & `external/{task}-{fold}.json`)
    so interrupted runs resume automatically without re-fitting finished panels.
  - `--audit-only` mode (~20-30s) fits only S = empty and S = N across all 14 tasks x 5 folds x 3
    families to output the benchmark health-check table before running all 256 subsets.
"""

from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from joblib import Parallel, delayed
import numpy as np
from threadpoolctl import threadpool_limits

from experiment.paths import SCORES_DIR
from experiment.benchmarks.protocol import (
    ALL_TASKS,
    DISPLAY_NAMES,
    FAMILIES,
    N_FOLDS,
    N_GROUPS,
    FastScaledRidge,
    fit_predict_subset,
    load_unified_task,
    prepare_panel,
    row_utilities,
    score_empty_panel,
    tune_linear_penalty,
)


# Schedule largest tasks first to avoid tail stragglers in multi-core execution
PRIORITY_ORDER = (
    "gisette",
    "isolet",
    "madelon",
    "digits",
    "spambase",
    "randhie",
    "fair",
    "abalone",
    "credit_card_fraud",
    "anes96",
    "breast_cancer",
    "diabetes",
    "star98",
    "wine",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(payload, allow_nan=False, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = sha256(raw).hexdigest()
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return digest


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _is_cached(out_dir: Path, task_id: str, fold_id: int, fraud_neg_ratio: int = 4) -> bool:
    stem = f"{task_id}-{fold_id}.json"
    v_path = out_dir / "validation" / stem
    e_path = out_dir / "external" / stem
    if not (v_path.exists() and e_path.exists()):
        return False
    try:
        if task_id == "credit_card_fraud":
            sampling = f"stratified_1_to_{fraud_neg_ratio}" if fraud_neg_ratio > 0 else "full"
            if json.loads(v_path.read_bytes())["meta"]["sampling"] != sampling:
                return False
        ext = json.loads(e_path.read_bytes())
        return ext.get("validation_sha256") == _file_sha256(v_path)
    except Exception:
        return False


def fit_and_score_panel(
    task_id: str,
    fold_id: int,
    fraud_neg_ratio: int,
    out_dir: Path,
    overwrite: bool = False,
    audit_only: bool = False,
) -> dict[str, Any]:
    """Worker entrypoint for one (task_id, fold_id) panel across Linear, CART, and LightGBM."""
    with threadpool_limits(limits=1):
        if not audit_only and not overwrite and _is_cached(out_dir, task_id, fold_id, fraud_neg_ratio):
            ext = json.loads(
                (out_dir / "external" / f"{task_id}-{fold_id}.json").read_bytes()
            )
            val = json.loads(
                (out_dir / "validation" / f"{task_id}-{fold_id}.json").read_bytes()
            )
            print(f"[skip cached] {task_id} fold {fold_id}", flush=True)
            return {
                "task_id": task_id,
                "fold_id": fold_id,
                "cached": True,
                "meta": val["meta"],
                "summary": ext["summary"],
            }

        t_start = perf_counter()
        X_df, y_all, folds, load_info = load_unified_task(
            task_id, fraud_neg_ratio=fraud_neg_ratio
        )
        panel = prepare_panel(task_id, X_df, y_all, folds, fold_id)

        # 1. Tune Linear penalty once on full feature set S = N (3-fold inner CV on fit rows)
        lambda_full = tune_linear_penalty(
            panel.X_fit,
            panel.y_fit,
            panel.is_clf,
            panel.classes,
            panel.fit_variance,
        )
        fast_ridge = (
            None
            if panel.is_clf
            else FastScaledRidge(panel=panel, lambda_full=lambda_full)
        )

        empty_val, empty_tst = score_empty_panel(panel)
        masks_to_fit = [255] if audit_only else list(range(1, 1 << N_GROUPS))

        val_tables: dict[str, dict[str, dict[str, list[float]]]] = {}
        tst_tables: dict[str, dict[str, dict[str, list[float]]]] = {}
        fam_timings: dict[str, float] = {}
        fam_summary: dict[str, dict[str, float]] = {}

        p_full = panel.X_fit.shape[1]

        for family in FAMILIES:
            tf0 = perf_counter()
            reg_val = {
                reg: {
                    "first": np.zeros(256, dtype=np.float64),
                    "second": np.zeros(256, dtype=np.float64),
                }
                for reg in ("pc", "random")
            }
            reg_tst = {
                reg: {
                    "first": np.zeros(256, dtype=np.float64),
                    "second": np.zeros(256, dtype=np.float64),
                }
                for reg in ("pc", "random")
            }

            # mask = 0: strictly identical empirical prior across Linear, CART, LightGBM
            for reg in ("pc", "random"):
                reg_val[reg]["first"][0], reg_val[reg]["second"][0] = empty_val[reg]
                reg_tst[reg]["first"][0], reg_tst[reg]["second"][0] = empty_tst[reg]

            for mask in masks_to_fit:
                cols = [
                    c for g in range(N_GROUPS) if (mask >> g) & 1 for c in panel.groups[g]
                ]
                lam_s = lambda_full * math.sqrt(len(cols) / p_full)

                if family == "linear" and fast_ridge is not None:
                    pred_val, pred_tst = fast_ridge.predict_val_tst(mask)
                else:
                    pred_val, pred_tst = fit_predict_subset(
                        family=family,
                        X_fit=panel.X_fit[:, cols],
                        y_fit=panel.y_fit,
                        X_val=panel.X_val[:, cols],
                        X_tst=panel.X_tst[:, cols],
                        is_clf=panel.is_clf,
                        classes=panel.classes,
                        lambda_s=lam_s,
                    )

                u_val = row_utilities(
                    pred_val,
                    panel.y_val,
                    panel.is_clf,
                    panel.classes,
                    panel.fit_variance,
                )
                u_tst = row_utilities(
                    pred_tst,
                    panel.y_tst,
                    panel.is_clf,
                    panel.classes,
                    panel.fit_variance,
                )

                for reg, ix_map in panel.val_cohorts.items():
                    reg_val[reg]["first"][mask] = float(u_val[ix_map["A"]].mean())
                    reg_val[reg]["second"][mask] = float(u_val[ix_map["D"]].mean())
                for reg, ix_map in panel.tst_cohorts.items():
                    reg_tst[reg]["first"][mask] = float(u_tst[ix_map["A"]].mean())
                    reg_tst[reg]["second"][mask] = float(u_tst[ix_map["D"]].mean())

            fam_timings[family] = round(perf_counter() - tf0, 4)
            u0_pc = 0.5 * (
                reg_tst["pc"]["first"][0] + reg_tst["pc"]["second"][0]
            )
            uN_pc = 0.5 * (
                reg_tst["pc"]["first"][255] + reg_tst["pc"]["second"][255]
            )
            u0_val = 0.5 * (
                reg_val["pc"]["first"][0] + reg_val["pc"]["second"][0]
            )
            uN_val = 0.5 * (
                reg_val["pc"]["first"][255] + reg_val["pc"]["second"][255]
            )
            fam_summary[family] = {
                "u_empty_val": float(u0_val),
                "u_full_val": float(uN_val),
                "delta_u_val": float(uN_val - u0_val),
                "u_empty_tst": float(u0_pc),
                "u_full_tst": float(uN_pc),
                "delta_u_tst": float(uN_pc - u0_pc),
            }

            if not audit_only:
                val_tables[family] = {
                    reg: {
                        "first": reg_val[reg]["first"].tolist(),
                        "second": reg_val[reg]["second"].tolist(),
                    }
                    for reg in ("pc", "random")
                }
                tst_tables[family] = {
                    reg: {
                        "first": reg_tst[reg]["first"].tolist(),
                        "second": reg_tst[reg]["second"].tolist(),
                    }
                    for reg in ("pc", "random")
                }

        # Verify empty-set strict alignment across all three families
        e_vals = [fam_summary[f]["u_empty_tst"] for f in FAMILIES]
        if max(e_vals) - min(e_vals) > 1e-15:
            raise AssertionError(f"Empty-model mismatch across families: {e_vals}")

        elapsed = round(perf_counter() - t_start, 3)
        meta = {
            "task_id": task_id,
            "display_name": DISPLAY_NAMES[task_id],
            "fold_id": fold_id,
            "task_type": panel.task_type,
            "is_clf": panel.is_clf,
            "n_classes": int(len(panel.classes)) if panel.is_clf else 0,
            "raw_rows_before_sampling": load_info["raw_rows_before_sampling"],
            "sampling": load_info["sampling"],
            "n_total": panel.n_total,
            "n_fit": int(len(panel.y_fit)),
            "n_val": int(len(panel.y_val)),
            "n_tst": int(len(panel.y_tst)),
            "val_pc_sizes": [
                int(len(panel.val_cohorts["pc"]["A"])),
                int(len(panel.val_cohorts["pc"]["D"])),
            ],
            "tst_pc_sizes": [
                int(len(panel.tst_cohorts["pc"]["A"])),
                int(len(panel.tst_cohorts["pc"]["D"])),
            ],
            "p_raw": panel.p_raw,
            "p_varying": panel.p_varying,
            "p_expanded": panel.p_expanded,
            "fit_median": panel.fit_median,
            "fit_variance": panel.fit_variance,
            "linear_lambda_N": lambda_full,
            "folds_sha256": panel.folds_sha256,
            "group_names": panel.group_names,
            "group_stats": panel.group_stats,
            "timings_s": {**fam_timings, "total_s": elapsed},
        }

        if not audit_only:
            stem = f"{task_id}-{fold_id}.json"
            val_payload = {
                "task_id": task_id,
                "fold_id": fold_id,
                "meta": meta,
                "families": val_tables,
            }
            v_sha = _atomic_write_json(out_dir / "validation" / stem, val_payload)
            ext_payload = {
                "task_id": task_id,
                "fold_id": fold_id,
                "validation_sha256": v_sha,
                "summary": fam_summary,
                "families": tst_tables,
            }
            _atomic_write_json(out_dir / "external" / stem, ext_payload)

        mode_tag = "audit" if audit_only else "done"
        deltas = " ".join(
            f"{f}:Δu={fam_summary[f]['delta_u_tst']:+.4f}" for f in FAMILIES
        )
        print(
            f"[{mode_tag}] {task_id}-{fold_id} ({elapsed:.2f}s, λ_N={lambda_full:g}) | {deltas}",
            flush=True,
        )
        return {
            "task_id": task_id,
            "fold_id": fold_id,
            "cached": False,
            "meta": meta,
            "summary": fam_summary,
        }


def write_health_summary(records: list[dict[str, Any]], out_csv: Path) -> None:
    """Aggregate fold-level diagnostics into the 14-task benchmark signal audit table."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_task.setdefault(rec["task_id"], []).append(rec)

    rows = []
    for task_id in sorted(by_task, key=lambda t: (by_task[t][0]["meta"]["n_total"], t)):
        items = sorted(by_task[task_id], key=lambda r: r["fold_id"])
        m0 = items[0]["meta"]
        tst_min_cohort = min(min(r["meta"]["tst_pc_sizes"]) for r in items)
        tst_max_cohort = max(max(r["meta"]["tst_pc_sizes"]) for r in items)
        g_min = min(r["meta"]["group_stats"]["group_size_min"] for r in items)
        g_max = max(r["meta"]["group_stats"]["group_size_max"] for r in items)
        g_mean = float(
            np.mean([r["meta"]["group_stats"]["group_size_mean"] for r in items])
        )
        max_cca = float(
            np.mean([r["meta"]["group_stats"]["max_inter_group_cca"] for r in items])
        )
        max_pw = float(
            np.mean(
                [r["meta"]["group_stats"]["max_cross_group_abs_corr"] for r in items]
            )
        )
        u_empty = float(
            np.mean([r["summary"]["linear"]["u_empty_tst"] for r in items])
        )
        fam_stats = {}
        for f in FAMILIES:
            u_full = float(np.mean([r["summary"][f]["u_full_tst"] for r in items]))
            du = float(np.mean([r["summary"][f]["delta_u_tst"] for r in items]))
            fam_stats[f"u_full_{f}"] = round(u_full, 6)
            fam_stats[f"delta_u_{f}"] = round(du, 6)
        max_du = max(fam_stats[f"delta_u_{f}"] for f in FAMILIES)
        admitted = int(m0["n_total"] >= 350 and max_du >= 0.02)
        reason = (
            "main"
            if admitted
            else ("small_sample_N<350" if m0["n_total"] < 350 else "low_signal_du<0.02")
        )
        rows.append(
            {
                "task_id": task_id,
                "display_name": m0["display_name"],
                "task_type": m0["task_type"],
                "sampling": m0["sampling"],
                "n_total": m0["n_total"],
                "p_raw": m0["p_raw"],
                "tst_cohort_min": tst_min_cohort,
                "tst_cohort_max": tst_max_cohort,
                "group_size_mean": round(g_mean, 2),
                "group_size_range": f"{g_min}--{g_max}" if g_min != g_max else str(g_min),
                "max_inter_group_cca": round(max_cca, 4),
                "max_cross_group_corr": round(max_pw, 4),
                "u_empty_tst": round(u_empty, 6),
                **fam_stats,
                "max_delta_u": round(max_du, 6),
                "admitted_main": admitted,
                "pool_assignment": reason,
                "folds_completed": len(items),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Benchmark Signal & Sample-Size Audit Summary ===", flush=True)
    header = (
        f"{'Task':<18} {'Type':<10} {'N':>6} {'TstMin':>6} {'u_empty':>8} "
        f"{'Δu(Lin)':>8} {'Δu(CART)':>9} {'Δu(LGBM)':>9} {'Pool':<18}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in rows:
        print(
            f"{r['task_id']:<18} {r['task_type']:<10} {r['n_total']:>6} "
            f"{r['tst_cohort_min']:>6} {r['u_empty_tst']:>8.4f} "
            f"{r['delta_u_linear']:>+8.4f} {r['delta_u_cart']:>+9.4f} "
            f"{r['delta_u_lgbm']:>+9.4f} {r['pool_assignment']:<18}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=list(ALL_TASKS),
        help="Subset of candidate tasks to run (default: all 14).",
    )
    ap.add_argument(
        "--folds",
        nargs="+",
        type=int,
        choices=range(N_FOLDS),
        default=list(range(N_FOLDS)),
        help="Folds to run (default: 0 1 2 3 4).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of outer parallel processes across (task, fold) panels.",
    )
    ap.add_argument(
        "--fraud-neg-ratio",
        type=int,
        default=4,
        help="Negative-to-positive stratified undersampling ratio for credit_card_fraud (default: 4 -> 1:4).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=SCORES_DIR,
        help="Output directory for Stage 1 cached score tables.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite already cached panels.",
    )
    ap.add_argument(
        "--audit-only",
        action="store_true",
        help="Fast pre-flight health check: fit only S=empty and S=N (~20-30s).",
    )
    args = ap.parse_args()

    ordered_tasks = [t for t in PRIORITY_ORDER if t in args.tasks] + [
        t for t in args.tasks if t not in PRIORITY_ORDER
    ]
    jobs = [(t, f) for t in ordered_tasks for f in dict.fromkeys(args.folds)]
    print(
        f"Stage 1 starting: {len(jobs)} (task, fold) panels x 3 families | "
        f"workers={args.workers} | fraud_ratio=1:{args.fraud_neg_ratio} | audit_only={args.audit_only}",
        flush=True,
    )
    t0 = perf_counter()
    records = Parallel(n_jobs=args.workers, prefer="processes")(
        delayed(fit_and_score_panel)(
            task_id=t,
            fold_id=f,
            fraud_neg_ratio=args.fraud_neg_ratio,
            out_dir=args.out,
            overwrite=args.overwrite,
            audit_only=args.audit_only,
        )
        for t, f in jobs
    )
    csv_name = "quick_health_check.csv" if args.audit_only else "stage1_health_check.csv"
    write_health_summary(records, args.out / csv_name)
    print(
        f"\nStage 1 finished {len(records)} panels in {perf_counter() - t0:.2f}s. Output: {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
