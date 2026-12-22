"""Evaluate SBE, PFI, and no-retraining ShapG (interventional permutation masking) and export Table A7."""

from __future__ import annotations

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
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

from joblib import Parallel, delayed
from loguru import logger
import numpy as np
import pandas as pd
from shapG import CharacteristicFunction, ShapGExplainer
from threadpoolctl import threadpool_limits

from eval_external_baselines import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    EPS,
    PFI_REPEATS,
    STAGE1_DIR,
    STAGE2_DIR,
    SingleFullPredictor,
    build_group_complete_to_sparse_graph,
    pick_lowest_pair_and_nominee,
)
from menus_and_eval import decompose_menus_exact, score_r2_nominees
from protocol import (
    FAMILIES,
    N_GROUPS,
    SEED,
    load_unified_task,
    prepare_panel,
    tune_linear_penalty,
)

logger.disable("shapG")
V2_DIR = Path(__file__).resolve().parent
PAPER_DIR = V2_DIR.parent / "paper-v2" / "paper"


class FastGroupPermMaskCharacteristic(CharacteristicFunction):
    """Exact interventional permutation-masking characteristic function on single model f_N."""

    def __init__(
        self,
        predictor: SingleFullPredictor,
        panel: Any,
        fold_id: int,
        n_draws: int = 10,
    ):
        super().__init__("GroupPermMask")
        self.predictor = predictor
        self.panel = panel
        rng = np.random.default_rng(SEED + 5000 + fold_id)
        self.perms = [rng.permutation(len(panel.X_val)) for _ in range(n_draws)]
        self.cache_by_mask: dict[int, float] = {}
        self.base_perm_X = [panel.X_val[p] for p in self.perms]
        v0 = [predictor.equal_share_val_utility(Xp, panel) for Xp in self.base_perm_X]
        self.v_empty = float(np.mean(v0))
        self.v_full = (
            predictor.equal_share_val_utility(panel.X_val, panel) - self.v_empty
        )

    def __call__(self, coalition: set[int], context: Any = None) -> float:
        if not coalition:
            return 0.0
        if len(coalition) == N_GROUPS:
            return self.v_full
        mask = 0
        for g in coalition:
            mask |= 1 << int(g)
        if mask in self.cache_by_mask:
            return self.cache_by_mask[mask]

        if bin(mask).count("1") <= N_GROUPS // 2:
            keep_cols = [c for g in sorted(coalition) for c in self.panel.groups[g]]
            vals = []
            for Xp in self.base_perm_X:
                Xm = Xp.copy()
                Xm[:, keep_cols] = self.panel.X_val[:, keep_cols]
                vals.append(self.predictor.equal_share_val_utility(Xm, self.panel))
        else:
            drop_groups = [g for g in range(N_GROUPS) if not ((mask >> g) & 1)]
            drop_cols = [c for g in drop_groups for c in self.panel.groups[g]]
            vals = []
            for Xp in self.base_perm_X:
                Xm = self.panel.X_val.copy()
                Xm[:, drop_cols] = Xp[:, drop_cols]
                vals.append(self.predictor.equal_share_val_utility(Xm, self.panel))

        out = float(np.mean(vals)) - self.v_empty
        self.cache_by_mask[mask] = out
        return out


def eval_panel(task_id: str, fold_id: int, lk: dict[str, Any]) -> list[dict[str, Any]]:
    with threadpool_limits(limits=1):
        X_df, y_all, folds, _ = load_unified_task(task_id, fraud_neg_ratio=4)
        panel = prepare_panel(task_id, X_df, y_all, folds, fold_id)
        lam = tune_linear_penalty(
            panel.X_fit, panel.y_fit, panel.is_clf, panel.classes, panel.fit_variance
        )
        G_cts = build_group_complete_to_sparse_graph(panel)

        stem = f"{task_id}-{fold_id}.json"
        v_obj = json.loads((STAGE1_DIR / "validation" / stem).read_bytes())
        e_obj = json.loads((STAGE1_DIR / "external" / stem).read_bytes())
        pairs = [(i, j) for i in range(N_GROUPS) for j in range(i + 1, N_GROUPS)]

        out_rows: list[dict[str, Any]] = []
        for fam in FAMILIES:
            Av = np.array(v_obj["families"][fam]["pc"]["first"], dtype=np.float64)
            Dv = np.array(v_obj["families"][fam]["pc"]["second"], dtype=np.float64)
            At = np.array(e_obj["families"][fam]["pc"]["first"], dtype=np.float64)
            Dt = np.array(e_obj["families"][fam]["pc"]["second"], dtype=np.float64)
            z_val = 0.5 * (Av + Dv)

            plan = lk["families"][fam]["pc"]
            up = plan["upstream"]
            nom = plan["nomination_r2"]
            menus = {int(k): val for k, val in up["menus"].items()}
            by_mask, _ = decompose_menus_exact(Av, Dv, At, Dt, menus, n=8, r=2)

            pred = SingleFullPredictor(
                fam, panel.X_fit, panel.y_fit, panel.is_clf, panel.classes, lam
            )

            # 1. SBE (16 subset fits upstream; 9 subset fits downstream)
            s1 = np.array([z_val[255 ^ (1 << i)] for i in range(N_GROUPS)])
            s1_best = [i for i in range(N_GROUPS) if abs(s1[i] - s1.max()) <= EPS]
            sbe_pairs_set: set[int] = set()
            for i in s1_best:
                s2 = {
                    j: z_val[255 ^ (1 << i) ^ (1 << j)]
                    for j in range(N_GROUPS)
                    if j != i
                }
                mx2 = max(s2.values())
                for j, sc in s2.items():
                    if abs(sc - mx2) <= EPS:
                        sbe_pairs_set.add((1 << i) | (1 << j))
            sbe_pairs = sorted(sbe_pairs_set)
            sbe_noms = s1_best

            # 2. PFI (1 full fit, 20 group permutations)
            u_base = pred.equal_share_val_utility(panel.X_val, panel)
            pfi_scores = np.zeros(N_GROUPS, dtype=np.float64)
            for g in range(N_GROUPS):
                rng = np.random.default_rng(SEED + 1000 * fold_id + g)
                cols = panel.groups[g]
                drops = []
                for _ in range(PFI_REPEATS):
                    Xp = panel.X_val.copy()
                    pix = rng.permutation(len(Xp))
                    Xp[:, cols] = Xp[pix][:, cols]
                    drops.append(u_base - pred.equal_share_val_utility(Xp, panel))
                pfi_scores[g] = float(fmean(drops))
            pfi_pairs, pfi_noms = pick_lowest_pair_and_nominee(pfi_scores, pairs)

            # 3. ShapG (1 full fit, Complete-to-Sparse graph + interventional permutation masking)
            pchar = FastGroupPermMaskCharacteristic(pred, panel, fold_id, n_draws=10)
            sv = ShapGExplainer(
                characteristic_function=pchar,
                depth=1,
                n_samples=8,
                verbose=False,
            ).explain(G_cts)
            shapg_scores = np.array([float(sv[g]) for g in range(N_GROUPS)])
            shapg_pairs, shapg_noms = pick_lowest_pair_and_nominee(shapg_scores, pairs)

            method_pairs = {
                "segment": up["chosen"]["segment"],
                "sbe": sbe_pairs,
                "pfi": pfi_pairs,
                "shapg": shapg_pairs,
            }
            method_noms = {
                "segment": nom["nominees"]["all"],
                "sbe": sbe_noms,
                "pfi": pfi_noms,
                "shapg": shapg_noms,
            }
            test_mats = {
                "L": {d: row["policy"] for d, row in by_mask.items()},
                "Fixed": {d: row["fixed"] for d, row in by_mask.items()},
                "Rv": {d: row["oracle"] for d, row in by_mask.items()},
            }
            ne = score_r2_nominees(method_noms, test_mats, n=8)

            for m_key in ("segment", "sbe", "pfi", "shapg"):
                picks = method_pairs[m_key]
                out_rows.append(
                    {
                        "task_id": task_id,
                        "fold_id": fold_id,
                        "family": fam,
                        "method": m_key,
                        "joint_L": float(fmean(by_mask[d]["policy"] for d in picks)),
                        "joint_Delete": float(fmean(by_mask[d]["delete"] for d in picks)),
                        "joint_Rv": float(fmean(by_mask[d]["oracle"] for d in picks)),
                        "nom_Rv": float(ne["Rv"][m_key]),
                        "nom_L": float(ne["L"][m_key]),
                    }
                )
        return out_rows


def fmt_num(x: float) -> str:
    val = round(float(x), 2)
    if abs(val) < 0.005:
        val = 0.0
    if val < 0:
        return f"$-${abs(val):.2f}"
    return f"{val:.2f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{fmt_num(lo)}, {fmt_num(hi)}]"


def main() -> None:
    t0 = perf_counter()
    hc = pd.read_csv(STAGE2_DIR / "health_check_tasks.csv")
    main_ids = sorted(hc[hc["admitted_main"] == 1]["task_id"].tolist())
    lock = json.loads((STAGE2_DIR / "lock.json").read_text(encoding="utf-8"))

    n_workers = max(1, (os.cpu_count() or 4) - 1)
    jobs = [(tid, fid, lock[f"{tid}-{fid}.json"]) for tid in main_ids for fid in range(5)]
    nested = Parallel(n_jobs=n_workers)(
        delayed(eval_panel)(tid, fid, lk) for (tid, fid, lk) in jobs
    )
    pdf = pd.DataFrame([r for b in nested for r in b])
    tdf = (
        pdf.groupby(["family", "method", "task_id"], as_index=False)[
            ["joint_L", "joint_Delete", "joint_Rv", "nom_Rv", "nom_L"]
        ]
        .mean()
        .sort_values(["family", "method", "task_id"])
    )
    tdf.to_csv(STAGE2_DIR / "external_baselines_perm_tasks.csv", index=False)

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(main_ids), size=(BOOTSTRAP_DRAWS, len(main_ids))
    )

    fam_titles = {"linear": "Linear", "cart": "CART", "lgbm": "LightGBM"}
    m_labels = {
        "segment": ("Segment / All", "256"),
        "sbe": ("SBE", "16 / 9"),
        "pfi": ("PFI", "1"),
        "shapg": ("ShapG (no retrain)", "1"),
    }

    tex_lines: list[str] = []
    sum_rows: list[dict[str, Any]] = []
    for fam in ("linear", "cart", "lgbm"):
        tex_lines.append("\\midrule")
        tex_lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{fam_titles[fam]}}}}} \\\\")
        sf = tdf[tdf["family"] == fam]
        ref = sf[sf["method"] == "segment"].sort_values("task_id")
        ref_nL = ref["nom_L"].to_numpy()
        ref_jL = ref["joint_L"].to_numpy()

        for mk in ("segment", "sbe", "pfi", "shapg"):
            sm = sf[sf["method"] == mk].sort_values("task_id")
            jL = float(sm["joint_L"].mean()) * 1000
            jD = float(sm["joint_Delete"].mean()) * 1000
            nR = float(sm["nom_Rv"].mean()) * 1000
            nL = float(sm["nom_L"].mean()) * 1000
            lbl, fits_s = m_labels[mk]
            if mk == "segment":
                ci_s = "---"
                j_lo = j_hi = n_lo = n_hi = 0.0
            else:
                dn = (ref_nL - sm["nom_L"].to_numpy()) * 1000
                bn = dn[draws].mean(axis=1)
                n_lo, n_hi = float(np.quantile(bn, 0.025)), float(np.quantile(bn, 0.975))
                dj = (ref_jL - sm["joint_L"].to_numpy()) * 1000
                bj = dj[draws].mean(axis=1)
                j_lo, j_hi = float(np.quantile(bj, 0.025)), float(np.quantile(bj, 0.975))
                ci_s = fmt_ci(n_lo, n_hi)
            tex_lines.append(
                f"{lbl} & {fits_s} & {jL:.2f} & {jD:.2f} & {nR:.2f} & {nL:.2f} & {ci_s} \\\\"
            )
            sum_rows.append(
                {
                    "family": fam,
                    "method": mk,
                    "fits": fits_s,
                    "joint_L": round(jL, 2),
                    "joint_Delete": round(jD, 2),
                    "joint_ci": fmt_ci(j_lo, j_hi) if mk != "segment" else "---",
                    "nom_Rv": round(nR, 2),
                    "nom_L": round(nL, 2),
                    "nom_ci": ci_s,
                }
            )

    if PAPER_DIR.exists():
        (PAPER_DIR / "external-baselines.tex").write_text(
            "\n".join(tex_lines) + "\n", encoding="utf-8"
        )
    pd.DataFrame(sum_rows).to_csv(
        STAGE2_DIR / "external_baselines_perm_summary.csv", index=False
    )
    print(f"Done in {perf_counter() - t0:.2f}s!")
    print("\n".join(tex_lines))


if __name__ == "__main__":
    main()
