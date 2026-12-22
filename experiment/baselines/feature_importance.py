r"""Evaluate external feature-selection & XAI baselines (SBE, PFI, ShapG) on the 11 benchmark tasks.

Baselines evaluated across Linear, CART, and LightGBM:
  1. SBE (Sequential Backward Elimination, Kohavi & John 1997):
     Greedy 2-step backward wrapper (8 -> 7 -> 6 groups, 15 subset evaluations instead of 256)
     for upstream joint deletion; 1-step backward elimination (LOCO: argmax_{i} z_{N\\{i}})
     for downstream advance nomination.
  2. PFI (Grouped Permutation Feature Importance, Breiman 2001):
     Trains ONLY ONE full model f_N on X_fit. On validation cohorts, jointly permutes each group's
     columns (20 deterministic repeats) and ranks groups by equal-share validation utility drop.
  3. ShapG (Single-model Post-Hoc Complete-to-Sparse ShapG, Zhao et al. 2025a,b):
     Trains ONLY ONE full model f_N on X_fit. Builds an 8-node group dependency graph on X_fit via
     Complete-to-Sparse rank deletion (`GraphBuilder.from_rank_deletion`), evaluates f_N under
     fit-mean feature masking over local depth-1 graph neighborhoods (`ShapGExplainer(depth=1)`),
     and deletes/nominates the lowest-attributed groups.
  4. ShapG-Wrapper (Graph-sparse coalition wrapper via Complete-to-Sparse ShapG):
     Uses the same Complete-to-Sparse 8-group graph (`depth=1`) on retrained subset utilities
     (evaluating only local graph neighborhoods rather than all 2^8 = 256 coalitions).

All selected pairs and nominees are scored on the exact same locked validation menus and external
test tables as Stage 2, with 50,000 paired task-level bootstrap intervals (`BOOTSTRAP_SEED = 819228`).
"""

from __future__ import annotations

import argparse
import os

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import json
import math
from statistics import fmean
from time import perf_counter
from typing import Any
import warnings

from joblib import Parallel, delayed
from loguru import logger
import numpy as np
import pandas as pd
from shapG import CharacteristicFunction, GraphBuilder, ShapGExplainer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from experiment.paths import BASELINES_DIR, EVALUATION_DIR, SCORES_DIR
from experiment.algorithms.decision_rules import decompose_menus_exact, score_r2_nominees
from experiment.benchmarks.protocol import (
    FAMILIES,
    N_GROUPS,
    SEED,
    load_unified_task,
    prepare_panel,
    row_utilities,
    tune_linear_penalty,
)

logger.disable("shapG")

BOOTSTRAP_SEED = 819228
BOOTSTRAP_DRAWS = 50_000
EPS = 1e-12
PFI_REPEATS = 20


class SingleFullPredictor:
    """Fits the exact Stage-1 full-panel predictor (S = N) once and predicts on arbitrary X."""

    def __init__(
        self,
        family: str,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        is_clf: bool,
        classes: np.ndarray,
        lambda_full: float,
    ):
        self.family = family
        self.is_clf = is_clf
        self.classes = classes
        n_fit, p_full = X_fit.shape
        min_leaf = max(5, math.ceil(0.03 * n_fit))

        if family == "linear":
            if is_clf:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    clf = LogisticRegression(
                        C=1.0 / max(lambda_full, 1e-12),
                        solver="lbfgs",
                        max_iter=500,
                        random_state=SEED,
                    )
                    clf.fit(X_fit, y_fit)
                self.model = clf
            else:
                reg = Ridge(alpha=lambda_full, fit_intercept=True)
                reg.fit(X_fit, y_fit)
                self.model = reg

        elif family == "cart":
            if is_clf:
                clf = DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    random_state=SEED,
                )
                clf.fit(X_fit, y_fit)
                K = len(classes)
                y_idx = np.searchsorted(classes, y_fit)
                leaf_fit = clf.apply(X_fit)
                counts = np.zeros((clf.tree_.node_count, K), dtype=np.float64)
                np.add.at(counts, (leaf_fit, y_idx), 1.0)
                self.leaf_probs = (counts + 0.5) / (
                    counts.sum(axis=1, keepdims=True) + 0.5 * K
                )
                self.model = clf
            else:
                reg = DecisionTreeRegressor(
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    random_state=SEED,
                )
                reg.fit(X_fit, y_fit)
                self.model = reg

        elif family == "lgbm":
            import lightgbm as lgb

            common_kw: dict[str, Any] = dict(
                n_estimators=50,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.08,
                min_child_samples=min_leaf,
                subsample=0.8,
                subsample_freq=1,
                random_state=SEED,
                n_jobs=1,
                verbose=-1,
                deterministic=True,
            )
            if p_full > 128:
                common_kw["force_col_wise"] = True
            if is_clf:
                if len(classes) == 2:
                    clf = lgb.LGBMClassifier(objective="binary", **common_kw)
                else:
                    clf = lgb.LGBMClassifier(
                        objective="multiclass", num_class=len(classes), **common_kw
                    )
                y_idx = np.searchsorted(classes, y_fit)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_fit, y_idx)
                self.model = clf
            else:
                reg = lgb.LGBMRegressor(objective="regression", **common_kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reg.fit(X_fit, y_fit)
                self.model = reg
        else:
            raise ValueError(f"Unknown family: {family}")

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        if self.family == "linear":
            if self.is_clf:
                probs = self.model.predict_proba(X)
                if len(self.model.classes_) != len(self.classes):
                    pos = np.searchsorted(self.classes, self.model.classes_)
                    aligned = np.zeros((len(X), len(self.classes)), dtype=np.float64)
                    aligned[:, pos] = probs
                    return aligned
                return probs
            return np.asarray(self.model.predict(X), dtype=np.float64)
        if self.family == "cart":
            if self.is_clf:
                return self.leaf_probs[self.model.apply(X)]
            return np.asarray(self.model.predict(X), dtype=np.float64)
        # lgbm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.is_clf:
                return np.asarray(self.model.predict_proba(X), dtype=np.float64)
            return np.asarray(self.model.predict(X), dtype=np.float64)

    def equal_share_val_utility(self, X_val: np.ndarray, panel: Any) -> float:
        preds = self.predict_scores(X_val)
        u_rows = row_utilities(
            preds, panel.y_val, panel.is_clf, panel.classes, panel.fit_variance
        )
        ix_a = panel.val_cohorts["pc"]["A"]
        ix_d = panel.val_cohorts["pc"]["D"]
        return 0.5 * (float(u_rows[ix_a].mean()) + float(u_rows[ix_d].mean()))


class GroupMaskCharacteristic(CharacteristicFunction):
    """Single-model post-hoc group masking characteristic function for ShapG (no retraining)."""

    def __init__(
        self,
        predictor: SingleFullPredictor,
        panel: Any,
        fit_baseline: np.ndarray,
    ):
        super().__init__("GroupMaskUtility")
        self.predictor = predictor
        self.panel = panel
        self.fit_baseline = fit_baseline
        X_empty = np.broadcast_to(fit_baseline, panel.X_val.shape).copy()
        self.v_empty = predictor.equal_share_val_utility(X_empty, panel)

    def __call__(self, coalition: set[int], context: Any = None) -> float:
        if not coalition:
            return 0.0
        X_masked = np.broadcast_to(self.fit_baseline, self.panel.X_val.shape).copy()
        keep_cols = [c for g in sorted(coalition) for c in self.panel.groups[g]]
        X_masked[:, keep_cols] = self.panel.X_val[:, keep_cols]
        return self.predictor.equal_share_val_utility(X_masked, self.panel) - self.v_empty


class CachedWrapperCharacteristic(CharacteristicFunction):
    """Wrapper utility characteristic function on the 8 groups (reads z_S - z_0)."""

    def __init__(self, z_val: np.ndarray):
        super().__init__("CachedWrapperUtility")
        self.z_val = z_val
        self.n_evals: set[int] = set()

    def __call__(self, coalition: set[int], context: Any = None) -> float:
        mask = 0
        for g in coalition:
            mask |= 1 << int(g)
        self.n_evals.add(mask)
        return float(self.z_val[mask] - self.z_val[0])


def build_group_complete_to_sparse_graph(panel: Any):
    """Construct an 8-node group graph on X_fit via Complete-to-Sparse (`from_rank_deletion`)."""
    reps = np.zeros((len(panel.X_fit), N_GROUPS), dtype=np.float64)
    for g in range(N_GROUPS):
        cols = panel.groups[g]
        Xg = panel.X_fit[:, cols]
        if Xg.shape[1] == 1:
            reps[:, g] = Xg[:, 0]
        else:
            Xc = Xg - Xg.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            proj = Xc @ vt[0]
            if np.max(np.abs(vt[0])) > 0 and vt[0][np.argmax(np.abs(vt[0]))] < 0:
                proj = -proj
            reps[:, g] = proj

    if panel.is_clf and len(panel.classes) > 2:
        # Multi-class target encoding via first canonical variate / class mean indicator norm
        K = len(panel.classes)
        Y_oh = np.eye(K, dtype=np.float64)[np.searchsorted(panel.classes, panel.y_fit)]
        Yc = Y_oh - Y_oh.mean(axis=0, keepdims=True)
        _, _, vt_y = np.linalg.svd(Yc, full_matrices=False)
        y_num = Yc @ vt_y[0]
    else:
        y_num = panel.y_fit.astype(np.float64)

    df_rep = pd.DataFrame(reps, columns=list(range(N_GROUPS)))
    return GraphBuilder.from_rank_deletion(
        df_rep,
        y_num,
        correlation_method="pearsonr",
        similarity_method="pearsonr",
    )


def pick_lowest_pair_and_nominee(
    scores: np.ndarray, pairs: list[tuple[int, int]]
) -> tuple[list[int], list[int]]:
    pair_sums = {(1 << i) | (1 << j): float(scores[i] + scores[j]) for (i, j) in pairs}
    m_pair = min(pair_sums.values())
    chosen_pairs = [d for d, v in pair_sums.items() if abs(v - m_pair) <= EPS]
    m_single = float(np.min(scores))
    chosen_noms = [i for i in range(N_GROUPS) if abs(float(scores[i]) - m_single) <= EPS]
    return chosen_pairs, chosen_noms


def evaluate_one_panel(
    task_id: str, fold_id: int, lock_entry: dict[str, Any], fraud_neg_ratio: int = 4
) -> list[dict[str, Any]]:
    with threadpool_limits(limits=1):
        X_df, y_all, folds, _ = load_unified_task(task_id, fraud_neg_ratio=fraud_neg_ratio)
        panel = prepare_panel(task_id, X_df, y_all, folds, fold_id)
        lambda_full = tune_linear_penalty(
            panel.X_fit, panel.y_fit, panel.is_clf, panel.classes, panel.fit_variance
        )
        fit_baseline = panel.X_fit.mean(axis=0)
        G_cts = build_group_complete_to_sparse_graph(panel)

        stem = f"{task_id}-{fold_id}.json"
        v_obj = json.loads((SCORES_DIR / "validation" / stem).read_bytes())
        e_obj = json.loads((SCORES_DIR / "external" / stem).read_bytes())
        pairs = [(i, j) for i in range(N_GROUPS) for j in range(i + 1, N_GROUPS)]

        out_rows: list[dict[str, Any]] = []
        for fam in FAMILIES:
            Av = np.array(v_obj["families"][fam]["pc"]["first"], dtype=np.float64)
            Dv = np.array(v_obj["families"][fam]["pc"]["second"], dtype=np.float64)
            At = np.array(e_obj["families"][fam]["pc"]["first"], dtype=np.float64)
            Dt = np.array(e_obj["families"][fam]["pc"]["second"], dtype=np.float64)
            z_val = 0.5 * (Av + Dv)

            plan = lock_entry["families"][fam]["pc"]
            up = plan["upstream"]
            nom = plan["nomination_r2"]
            menus = {int(k): val for k, val in up["menus"].items()}
            by_mask, _ = decompose_menus_exact(Av, Dv, At, Dt, menus, n=8, r=2)

            # Fit ONE single full model f_N
            pred_full = SingleFullPredictor(
                fam, panel.X_fit, panel.y_fit, panel.is_clf, panel.classes, lambda_full
            )

            # 1. SBE (Sequential Backward Elimination: 8 -> 7 -> 6; Step 1 = LOCO for nomination)
            s1 = np.array([z_val[255 ^ (1 << i)] for i in range(N_GROUPS)])
            s1_best = [i for i in range(N_GROUPS) if abs(s1[i] - s1.max()) <= EPS]
            sbe_pairs_set: set[int] = set()
            for i in s1_best:
                s2 = {j: z_val[255 ^ (1 << i) ^ (1 << j)] for j in range(N_GROUPS) if j != i}
                mx2 = max(s2.values())
                for j, sc in s2.items():
                    if abs(sc - mx2) <= EPS:
                        sbe_pairs_set.add((1 << i) | (1 << j))
            sbe_pairs = sorted(sbe_pairs_set)
            sbe_noms = s1_best

            # 2. PFI (Grouped Permutation Feature Importance on f_N, 20 repeats)
            u_base = pred_full.equal_share_val_utility(panel.X_val, panel)
            pfi_scores = np.zeros(N_GROUPS, dtype=np.float64)
            for g in range(N_GROUPS):
                rng = np.random.default_rng(SEED + 1000 * fold_id + g)
                cols = panel.groups[g]
                drops = []
                for _ in range(PFI_REPEATS):
                    X_perm = panel.X_val.copy()
                    perm_ix = rng.permutation(len(X_perm))
                    X_perm[:, cols] = X_perm[perm_ix][:, cols]
                    drops.append(u_base - pred_full.equal_share_val_utility(X_perm, panel))
                pfi_scores[g] = float(fmean(drops))
            pfi_pairs, pfi_noms = pick_lowest_pair_and_nominee(pfi_scores, pairs)

            # 3. ShapG (Single-Model Post-Hoc + Complete-to-Sparse graph, depth=1)
            mask_char = GroupMaskCharacteristic(pred_full, panel, fit_baseline)
            expl_post = ShapGExplainer(
                characteristic_function=mask_char,
                depth=1,
                n_samples=8,
                approximate_by_ratio=False,
                verbose=False,
            )
            sv_post = expl_post.explain(G_cts)
            shapg_scores = np.array([float(sv_post[g]) for g in range(N_GROUPS)])
            shapg_pairs, shapg_noms = pick_lowest_pair_and_nominee(shapg_scores, pairs)

            # 4. ShapG-Wrapper (Complete-to-Sparse graph depth=1 on wrapper utility table)
            wrap_char = CachedWrapperCharacteristic(z_val)
            expl_wrap = ShapGExplainer(
                characteristic_function=wrap_char,
                depth=1,
                n_samples=8,
                approximate_by_ratio=False,
                verbose=False,
            )
            sv_wrap = expl_wrap.explain(G_cts)
            shapg_w_scores = np.array([float(sv_wrap[g]) for g in range(N_GROUPS)])
            shapg_w_pairs, shapg_w_noms = pick_lowest_pair_and_nominee(shapg_w_scores, pairs)

            method_pairs = {
                "segment_ref": up["chosen"]["segment"],
                "shapley_ref": up["chosen"]["shapley"],
                "sbe": sbe_pairs,
                "pfi": pfi_pairs,
                "shapg": shapg_pairs,
                "shapg_wrapper": shapg_w_pairs,
            }
            method_noms = {
                "all_ref": nom["nominees"]["all"],
                "initial_ref": nom["nominees"]["initial"],
                "sbe": sbe_noms,
                "pfi": pfi_noms,
                "shapg": shapg_noms,
                "shapg_wrapper": shapg_w_noms,
            }

            test_mats = {
                "L": {d: row["policy"] for d, row in by_mask.items()},
                "Fixed": {d: row["fixed"] for d, row in by_mask.items()},
                "Rv": {d: row["oracle"] for d, row in by_mask.items()},
            }
            nom_eval = score_r2_nominees(method_noms, test_mats, n=8)

            for m_key in ("segment_ref", "shapley_ref", "sbe", "pfi", "shapg", "shapg_wrapper"):
                picks = method_pairs[m_key]
                n_key = "all_ref" if m_key == "segment_ref" else ("initial_ref" if m_key == "shapley_ref" else m_key)
                out_rows.append(
                    {
                        "task_id": task_id,
                        "fold_id": fold_id,
                        "family": fam,
                        "method": m_key,
                        "joint_L": float(fmean(by_mask[d]["policy"] for d in picks)),
                        "joint_Delete": float(fmean(by_mask[d]["delete"] for d in picks)),
                        "joint_Choose": float(fmean(by_mask[d]["choose"] for d in picks)),
                        "joint_Fixed": float(fmean(by_mask[d]["fixed"] for d in picks)),
                        "joint_Rv": float(fmean(by_mask[d]["oracle"] for d in picks)),
                        "nom_key": n_key,
                        "nom_L": float(nom_eval["L"][n_key]),
                        "nom_Fixed": float(nom_eval["Fixed"][n_key]),
                        "nom_Rv": float(nom_eval["Rv"][n_key]),
                        "graph_edges": int(G_cts.number_of_edges()),
                        "wrapper_coalitions_queried": int(len(wrap_char.n_evals)),
                    }
                )
        return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fraud-neg-ratio", type=int, default=4)
    args = parser.parse_args()
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    hc = pd.read_csv(EVALUATION_DIR / "health_check_tasks.csv")
    main_ids = sorted(hc[hc["admitted_main"] == 1]["task_id"].tolist())
    lock = json.loads((EVALUATION_DIR / "lock.json").read_text())

    jobs = [(tid, fid, lock[f"{tid}-{fid}.json"]) for tid in main_ids for fid in range(5)]
    nested = Parallel(n_jobs=max(1, args.workers))(
        delayed(evaluate_one_panel)(tid, fid, lk, args.fraud_neg_ratio) for (tid, fid, lk) in jobs
    )
    panel_df = pd.DataFrame([r for blk in nested for r in blk])
    panel_df.to_csv(BASELINES_DIR / "external_baselines_panels.csv", index=False)

    task_df = (
        panel_df.groupby(["family", "method", "nom_key", "task_id"], as_index=False)[
            [
                "joint_L",
                "joint_Delete",
                "joint_Choose",
                "joint_Fixed",
                "joint_Rv",
                "nom_L",
                "nom_Fixed",
                "nom_Rv",
                "graph_edges",
                "wrapper_coalitions_queried",
            ]
        ]
        .mean()
        .sort_values(["family", "method", "task_id"])
    )
    task_df.to_csv(BASELINES_DIR / "external_baselines_tasks.csv", index=False)

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(main_ids), size=(BOOTSTRAP_DRAWS, len(main_ids))
    )

    summary_rows = []
    for fam in FAMILIES:
        sub_f = task_df[task_df["family"] == fam]
        ref_seg = (
            sub_f[sub_f["method"] == "segment_ref"]
            .sort_values("task_id")["joint_L"]
            .to_numpy()
        )
        ref_all = (
            sub_f[sub_f["method"] == "segment_ref"]
            .sort_values("task_id")["nom_L"]
            .to_numpy()
        )
        for m_key in ("segment_ref", "shapley_ref", "sbe", "pfi", "shapg", "shapg_wrapper"):
            sub_m = sub_f[sub_f["method"] == m_key].sort_values("task_id")
            v_jL = sub_m["joint_L"].to_numpy()
            v_nL = sub_m["nom_L"].to_numpy()

            d_j = ref_seg - v_jL
            b_j = d_j[draws].mean(axis=1)
            j_lo, j_hi = np.quantile(b_j, [0.025, 0.975])

            d_n = ref_all - v_nL
            b_n = d_n[draws].mean(axis=1)
            n_lo, n_hi = np.quantile(b_n, [0.025, 0.975])

            summary_rows.append(
                {
                    "family": fam,
                    "method": m_key,
                    "joint_L": float(v_jL.mean()),
                    "joint_L_median": float(np.median(v_jL)),
                    "joint_Delete": float(sub_m["joint_Delete"].mean()),
                    "joint_Choose": float(sub_m["joint_Choose"].mean()),
                    "joint_Fixed": float(sub_m["joint_Fixed"].mean()),
                    "joint_Rv": float(sub_m["joint_Rv"].mean()),
                    "seg_minus_row_L": float(d_j.mean()),
                    "seg_ci_lo": float(j_lo),
                    "seg_ci_hi": float(j_hi),
                    "seg_wtl": f"{int(np.sum(d_j < -EPS))}/{int(np.sum(np.abs(d_j) <= EPS))}/{int(np.sum(d_j > EPS))}",
                    "nom_key": sub_m["nom_key"].iloc[0],
                    "nom_Rv": float(sub_m["nom_Rv"].mean()),
                    "nom_Fixed": float(sub_m["nom_Fixed"].mean()),
                    "nom_L": float(v_nL.mean()),
                    "nom_L_median": float(np.median(v_nL)),
                    "all_minus_row_nomL": float(d_n.mean()),
                    "all_ci_lo": float(n_lo),
                    "all_ci_hi": float(n_hi),
                    "all_wtl": f"{int(np.sum(d_n < -EPS))}/{int(np.sum(np.abs(d_n) <= EPS))}/{int(np.sum(d_n > EPS))}",
                    "avg_graph_edges": float(sub_m["graph_edges"].mean()),
                    "avg_coalitions_queried": float(sub_m["wrapper_coalitions_queried"].mean()),
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(BASELINES_DIR / "external_baselines_summary.csv", index=False)

    print(f"Completed 55 panels x 3 families in {perf_counter() - t0:.2f}s!\n")
    for fam in FAMILIES:
        print(f"=== {fam.upper()} (x 10^-3) ===")
        sf = sum_df[sum_df["family"] == fam].copy()
        for c in [
            "joint_L",
            "joint_L_median",
            "joint_Delete",
            "joint_Choose",
            "joint_Fixed",
            "joint_Rv",
            "seg_minus_row_L",
            "seg_ci_lo",
            "seg_ci_hi",
            "nom_Rv",
            "nom_Fixed",
            "nom_L",
            "nom_L_median",
            "all_minus_row_nomL",
            "all_ci_lo",
            "all_ci_hi",
        ]:
            sf[c] = (sf[c] * 1000).round(2)
        print(
            sf[
                [
                    "method",
                    "joint_L",
                    "joint_Delete",
                    "joint_Rv",
                    "seg_wtl",
                    "seg_ci_lo",
                    "seg_ci_hi",
                    "nom_Rv",
                    "nom_L",
                    "all_wtl",
                    "all_ci_lo",
                    "all_ci_hi",
                ]
            ].to_string(index=False)
        )
        print(
            f"  Avg Complete-to-Sparse edges: {sf['avg_graph_edges'].iloc[0]:.1f}/28, "
            f"avg coalitions queried by ShapG: {sf['avg_coalitions_queried'].iloc[0]:.1f}/256\n"
        )


if __name__ == "__main__":
    main()
