"""Stage 3: Unified 500-seed paired controlled simulations (Simulation A & Simulation B).

Pair 500 seeds (900000..900499) across simulation settings
with common sample sizes (n_fit = 256 [128 cohort A + 128 cohort D], n_val_A = n_val_D = 128):

  1. Simulation A (Gaussian linear signal-proxy pairs, scanning 12 correlations
     rho in {0, 0.1, ..., 0.95, 0.99}):
     - Fits 3-fold-CV tuned Ridge (`linear`, subset-scaled penalty, free intercept) across all 256
       subsets in batched normal equations and evaluates population utility analytically in closed
       form (zero test Monte Carlo noise).
     - Tracks tie-breaking (`Restricted - Initial`) vs. outside-initial-set (`All - Restricted`)
       contributions across Rv, Fixed Menu, and Locked Menu (L).

  2. Simulation B (Nonlinear reference-range threshold + interaction substitutes, fixed rho = 0.90):
     - Clinical reference-interval abnormality DGP with two-sided thresholds |X_{2m-1}| > tau_0
       and sign interactions across cohorts A and D, where X_{2m} is a rho = 0.90 proxy for X_{2m-1}.
     - Runs Linear, CART, and LightGBM side-by-side on the exact same 500 datasets and evaluates
       test utility on a shared 10,000-row population sample (5,000 cohort A + 5,000 cohort D)
       per seed across Rv, Fixed Menu, and Locked Menu (L).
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
from collections import defaultdict
from collections.abc import Iterable
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter
from typing import Any

from joblib import Parallel, delayed
import numpy as np
from scipy import special
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from experiment.paths import SIMULATIONS_DIR
from experiment.algorithms.decision_rules import (
    CORE_NOMINATION_METHODS,
    evaluate_menus_fast,
    freeze_menus,
    score_r2_nominees,
    select_r2_nominees,
)
from experiment.benchmarks.protocol import (
    FAMILIES,
    LINEAR_GRID,
    N_GROUPS,
    fit_predict_subset,
    row_utilities,
    tune_linear_penalty,
)
from experiment.algorithms.segment_regret import EPS, solve_segment
from experiment.reports.cross_reference import compare_references


SEED_START = 900_000
DEFAULT_N_SEEDS = 500
N_FIT_PER_COHORT = 128  # 256 total fit rows
N_VAL_PER_COHORT = 128  # 128 val_A + 128 val_D
N_POP_PER_COHORT = 5_000  # 10,000 total population evaluation rows for Simulation B

RHO_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
SIM_B_RHO = 0.90
TAU_75 = 0.6744897501960817  # Phi^{-1}(0.75) so P(|Z| > TAU_75) = 0.5 for Z ~ N(0, 1)

SUBSETS_BY_SIZE = [
    np.array(list(combinations(range(N_GROUPS), k)), dtype=np.intp)
    for k in range(1, N_GROUPS + 1)
]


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


def _student_ci(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean_v = float(fmean(values))
    if n <= 1:
        return dict(mean=mean_v, se=0.0, low=mean_v, high=mean_v)
    se = float(stdev(values) / math.sqrt(n))
    rad = float(student_t.ppf(0.975, n - 1)) * se
    return dict(mean=mean_v, se=se, low=mean_v - rad, high=mean_v + rad)


def _paired_covariates(
    stream: np.random.Generator,
    n_rows: int,
    rho: float,
    pairs: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated 8-feature Gaussian matrix using paired base normals across rho."""
    x = stream.standard_normal((n_rows, N_GROUPS))
    scale_orth = math.sqrt(max(0.0, 1.0 - rho * rho))
    for sig_col, prox_col in pairs:
        x[:, prox_col] = rho * x[:, sig_col] + scale_orth * x[:, prox_col]
    eps = stream.standard_normal(n_rows)
    return x, eps


def _spawn_layout(seed: int) -> tuple[np.ndarray, list[tuple[int, int]], list[np.random.Generator]]:
    s_perm, *streams = np.random.default_rng(seed).spawn(7)
    perm = s_perm.permutation(N_GROUPS)
    pairs = []
    for g in range(4):
        sig = int(np.flatnonzero(perm == 2 * g)[0])
        prox = int(np.flatnonzero(perm == 2 * g + 1)[0])
        pairs.append((sig, prox))
    return perm, pairs, streams


def _batched_scaled_ridge(
    X_fit: np.ndarray, y_fit: np.ndarray, lambda_full: float
) -> tuple[np.ndarray, np.ndarray]:
    """Solve all 255 nonempty Ridge subsets with free intercept and lambda_S = lambda_N * sqrt(|S|/8)."""
    x_mean = X_fit.mean(axis=0)
    y_mean = float(y_fit.mean())
    Xc = X_fit - x_mean
    yc = y_fit - y_mean
    gram = Xc.T @ Xc
    cross = Xc.T @ yc

    slopes = np.zeros((256, N_GROUPS), dtype=np.float64)
    for k_idx, cols in enumerate(SUBSETS_BY_SIZE, start=1):
        lam_s = lambda_full * math.sqrt(k_idx / N_GROUPS)
        ids = (1 << cols).sum(axis=1)
        systems = gram[cols[:, :, None], cols[:, None, :]].copy()
        systems[:, np.arange(k_idx), np.arange(k_idx)] += lam_s
        sol = np.linalg.solve(systems, cross[cols, None])[:, :, 0]
        slopes[ids[:, None], cols] = sol

    intercepts = y_mean - slopes @ x_mean
    intercepts[0] = y_mean
    return intercepts, slopes


def _analytic_clipped_gaussian_utility(
    intercepts: np.ndarray,
    slopes: np.ndarray,
    beta_true: np.ndarray,
    cov: np.ndarray,
    noise_var: float,
    fit_variance: float,
) -> np.ndarray:
    """Exact closed-form E[1 - min(1, (Y - yhat)^2 / fit_variance)] under Gaussian linear DGP."""
    # Residual Z = Y - (b0 + X w) = -b0 + X (beta_true - w) + eps ~ N(mu, v)
    mu = -intercepts  # shape (256,)
    diff = beta_true[None, :] - slopes  # shape (256, 8)
    v = noise_var + np.sum((diff @ cov) * diff, axis=1)  # shape (256,)
    sigma_z = np.sqrt(v)
    s = math.sqrt(fit_variance)

    a = (-s - mu) / sigma_z
    b = (s - mu) / sigma_z
    phi_a = np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    phi_b = np.exp(-0.5 * b * b) / math.sqrt(2.0 * math.pi)
    prob = special.ndtr(b) - special.ndtr(a)

    val = (
        (1.0 - (mu * mu + v) / fit_variance) * prob
        - (2.0 * mu * sigma_z / fit_variance) * (phi_a - phi_b)
        - (v / fit_variance) * (a * phi_a - b * phi_b)
    )
    return np.clip(val, 0.0, 1.0)


def run_sim_a_seed(
    seed: int,
    rhos: tuple[float, ...] = RHO_GRID,
    *,
    reference_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run one paired seed, optionally retaining the Table A9 cross-reference scores."""
    with threadpool_limits(limits=1):
        out_rows = []
        for rho in rhos:
            _, pairs, streams = _spawn_layout(seed)
            s_fitA, s_fitD, s_valA, s_valD, _, _ = streams

            beta = np.zeros((2, N_GROUPS), dtype=np.float64)
            cov = np.eye(N_GROUPS, dtype=np.float64)
            for g, (sig, prox) in enumerate(pairs):
                beta[0, sig] = 1.0 - 0.25 * g
                beta[1, sig] = 0.25 + 0.25 * g
                cov[sig, prox] = cov[prox, sig] = rho

            x_fA, e_fA = _paired_covariates(s_fitA, N_FIT_PER_COHORT, rho, pairs)
            x_fD, e_fD = _paired_covariates(s_fitD, N_FIT_PER_COHORT, rho, pairs)
            y_fA = x_fA @ beta[0] + e_fA
            y_fD = x_fD @ beta[1] + e_fD
            X_fit = np.vstack([x_fA, x_fD])
            y_fit = np.concatenate([y_fA, y_fD])
            fit_var = float(np.var(y_fit, dtype=np.float64, ddof=0))

            x_vA, e_vA = _paired_covariates(s_valA, N_VAL_PER_COHORT, rho, pairs)
            x_vD, e_vD = _paired_covariates(s_valD, N_VAL_PER_COHORT, rho, pairs)
            y_vA = x_vA @ beta[0] + e_vA
            y_vD = x_vD @ beta[1] + e_vD

            lam_N = tune_linear_penalty(
                X_fit, y_fit, is_clf=False, classes=np.array([]), fit_variance=fit_var, grid=LINEAR_GRID
            )
            b0, slopes = _batched_scaled_ridge(X_fit, y_fit, lam_N)

            # Validation utilities (256,)
            pred_vA = x_vA @ slopes.T + b0[None, :]
            pred_vD = x_vD @ slopes.T + b0[None, :]
            A_val = np.clip(
                1.0 - np.minimum(np.square(y_vA[:, None] - pred_vA) / fit_var, 1.0),
                0.0,
                1.0,
            ).mean(axis=0)
            D_val = np.clip(
                1.0 - np.minimum(np.square(y_vD[:, None] - pred_vD) / fit_var, 1.0),
                0.0,
                1.0,
            ).mean(axis=0)

            # Lock decisions and menus strictly on validation before computing population scores
            val_seg = solve_segment(A_val, D_val, n=N_GROUPS, r=2)
            menus = freeze_menus(A_val, D_val, n=N_GROUPS, r=2)
            nom_lock = select_r2_nominees(A_val, D_val, val_seg["risks"], n=N_GROUPS)

            # Analytic population utilities (zero test sampling noise)
            A_pop = _analytic_clipped_gaussian_utility(
                b0, slopes, beta[0], cov, noise_var=1.0, fit_variance=fit_var
            )
            D_pop = _analytic_clipped_gaussian_utility(
                b0, slopes, beta[1], cov, noise_var=1.0, fit_variance=fit_var
            )

            if reference_rows is not None:
                reference_rows.extend(
                    {"rho": rho, **row}
                    for row in compare_references(A_val, D_val, A_pop, D_pop, menus)
                )

            pop_eval = evaluate_menus_fast(menus, A_pop, D_pop, n=N_GROUPS, r=2)
            pop_matrices = {
                "Rv": {d: r["oracle"] for d, r in pop_eval.items()},
                "Fixed": {d: r["fixed"] for d, r in pop_eval.items()},
                "L": {d: r["policy"] for d, r in pop_eval.items()},
            }
            scored = score_r2_nominees(nom_lock["nominees"], pop_matrices, n=N_GROUPS)

            u_empty = 0.5 * float(A_pop[0] + D_pop[0])
            u_full = 0.5 * float(A_pop[255] + D_pop[255])
            for metric_key, m_vals in scored.items():
                out_rows.append(
                    {
                        "sim": "A_linear_sweep",
                        "family": "linear",
                        "rho": rho,
                        "seed": seed,
                        "lambda_N": lam_N,
                        "u_empty_pop": u_empty,
                        "u_full_pop": u_full,
                        "delta_u_pop": u_full - u_empty,
                        "certified_g_ge_cI": nom_lock["profile"]["certified_g_ge_cI"],
                        "picked_outside_I": nom_lock["picked_outside_I"],
                        "metric": metric_key,
                        **{m: m_vals[m] for m in CORE_NOMINATION_METHODS},
                    }
                )
        return out_rows


def _sim_a_with_references(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return both outputs from one fit so each comparison shares the same draw."""
    references: list[dict[str, Any]] = []
    rows = run_sim_a_seed(seed, reference_rows=references)
    return rows, references


def summarize_references(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize paired H-minus-G differences with one observation per seed."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["rho"], row["metric"], row["target"]].append(row)
    summary = []
    for (rho, metric, target), group in sorted(groups.items()):
        diffs = [row["H_minus_G"] for row in group]
        ci = _student_ci(diffs)
        summary.append(
            {
                "rho": rho,
                "metric": metric,
                "target": target,
                "n": len(group),
                "changed": sum(row["changed"] for row in group),
                "G_all": fmean(row["G_all"] for row in group),
                "H_all": fmean(row["H_all"] for row in group),
                "H_minus_G": ci["mean"],
                "low": ci["low"],
                "high": ci["high"],
                "wins": sum(x < -EPS for x in diffs),
                "ties": sum(abs(x) <= EPS for x in diffs),
                "losses": sum(x > EPS for x in diffs),
            }
        )
    return summary


def _nonlinear_response(
    x: np.ndarray,
    eps: np.ndarray,
    sig_cols: list[int],
    cohort: int,
) -> np.ndarray:
    """Clinical abnormal-range threshold + pathway sign-interaction DGP."""
    # Two-sided abnormal reference-range indicators in {-1, +1} (zero linear correlation with X!)
    s = [2.0 * (np.abs(x[:, c]) > TAU_75).astype(np.float64) - 1.0 for c in sig_cols]
    if cohort == 0:
        inter = np.where(x[:, sig_cols[0]] * x[:, sig_cols[1]] >= 0.0, 1.0, -1.0)
        signal = 1.6 * s[0] + 1.2 * s[1] + 0.8 * s[2] + 0.4 * s[3] + 0.6 * inter
    else:
        inter = np.where(x[:, sig_cols[2]] * x[:, sig_cols[3]] >= 0.0, 1.0, -1.0)
        signal = 0.4 * s[0] + 0.8 * s[1] + 1.2 * s[2] + 1.6 * s[3] - 0.6 * inter
    return signal + 0.5 * eps


def run_sim_b_seed(seed: int, rho: float = SIM_B_RHO) -> list[dict[str, Any]]:
    """Run Linear, CART, and LightGBM on one shared nonlinear substitute panel (rho = 0.90)."""
    with threadpool_limits(limits=1):
        _, pairs, streams = _spawn_layout(seed)
        s_fitA, s_fitD, s_valA, s_valD, s_popA, s_popD = streams
        sig_cols = [sig for sig, _ in pairs]

        x_fA, e_fA = _paired_covariates(s_fitA, N_FIT_PER_COHORT, rho, pairs)
        x_fD, e_fD = _paired_covariates(s_fitD, N_FIT_PER_COHORT, rho, pairs)
        y_fA = _nonlinear_response(x_fA, e_fA, sig_cols, cohort=0)
        y_fD = _nonlinear_response(x_fD, e_fD, sig_cols, cohort=1)
        X_fit = np.vstack([x_fA, x_fD])
        y_fit = np.concatenate([y_fA, y_fD])

        # Fit-only standardization & fit response variance (strictly shared across 3 families)
        mean_fit = X_fit.mean(axis=0)
        std_fit = X_fit.std(axis=0, ddof=0)
        std_fit = np.where(std_fit > 0, std_fit, 1.0)
        X_fit_s = (X_fit - mean_fit) / std_fit
        fit_var = float(np.var(y_fit, dtype=np.float64, ddof=0))
        y_fit_mean = float(np.mean(y_fit))

        x_vA, e_vA = _paired_covariates(s_valA, N_VAL_PER_COHORT, rho, pairs)
        x_vD, e_vD = _paired_covariates(s_valD, N_VAL_PER_COHORT, rho, pairs)
        y_vA = _nonlinear_response(x_vA, e_vA, sig_cols, cohort=0)
        y_vD = _nonlinear_response(x_vD, e_vD, sig_cols, cohort=1)
        X_val_s = (np.vstack([x_vA, x_vD]) - mean_fit) / std_fit

        x_pA, e_pA = _paired_covariates(s_popA, N_POP_PER_COHORT, rho, pairs)
        x_pD, e_pD = _paired_covariates(s_popD, N_POP_PER_COHORT, rho, pairs)
        y_pA = _nonlinear_response(x_pA, e_pA, sig_cols, cohort=0)
        y_pD = _nonlinear_response(x_pD, e_pD, sig_cols, cohort=1)
        X_pop_s = (np.vstack([x_pA, x_pD]) - mean_fit) / std_fit

        lam_N = tune_linear_penalty(
            X_fit_s,
            y_fit,
            is_clf=False,
            classes=np.array([]),
            fit_variance=fit_var,
            grid=LINEAR_GRID,
        )
        b0_lin, slopes_lin = _batched_scaled_ridge(X_fit_s, y_fit, lam_N)

        # Shared empty-set scores (mask = 0)
        u_vA_0 = float(
            row_utilities(
                np.full(N_VAL_PER_COHORT, y_fit_mean),
                y_vA,
                False,
                np.array([]),
                fit_var,
            ).mean()
        )
        u_vD_0 = float(
            row_utilities(
                np.full(N_VAL_PER_COHORT, y_fit_mean),
                y_vD,
                False,
                np.array([]),
                fit_var,
            ).mean()
        )
        u_pA_0 = float(
            row_utilities(
                np.full(N_POP_PER_COHORT, y_fit_mean),
                y_pA,
                False,
                np.array([]),
                fit_var,
            ).mean()
        )
        u_pD_0 = float(
            row_utilities(
                np.full(N_POP_PER_COHORT, y_fit_mean),
                y_pD,
                False,
                np.array([]),
                fit_var,
            ).mean()
        )

        out_rows = []
        for family in FAMILIES:
            A_val = np.zeros(256, dtype=np.float64)
            D_val = np.zeros(256, dtype=np.float64)
            A_pop = np.zeros(256, dtype=np.float64)
            D_pop = np.zeros(256, dtype=np.float64)
            A_val[0], D_val[0] = u_vA_0, u_vD_0
            A_pop[0], D_pop[0] = u_pA_0, u_pD_0

            if family == "linear":
                p_val_all = X_val_s @ slopes_lin.T + b0_lin[None, :]
                p_pop_all = X_pop_s @ slopes_lin.T + b0_lin[None, :]
                u_vA = np.clip(
                    1.0
                    - np.minimum(
                        np.square(y_vA[:, None] - p_val_all[:N_VAL_PER_COHORT, 1:])
                        / fit_var,
                        1.0,
                    ),
                    0.0,
                    1.0,
                ).mean(axis=0)
                u_vD = np.clip(
                    1.0
                    - np.minimum(
                        np.square(y_vD[:, None] - p_val_all[N_VAL_PER_COHORT:, 1:])
                        / fit_var,
                        1.0,
                    ),
                    0.0,
                    1.0,
                ).mean(axis=0)
                u_pA = np.clip(
                    1.0
                    - np.minimum(
                        np.square(y_pA[:, None] - p_pop_all[:N_POP_PER_COHORT, 1:])
                        / fit_var,
                        1.0,
                    ),
                    0.0,
                    1.0,
                ).mean(axis=0)
                u_pD = np.clip(
                    1.0
                    - np.minimum(
                        np.square(y_pD[:, None] - p_pop_all[N_POP_PER_COHORT:, 1:])
                        / fit_var,
                        1.0,
                    ),
                    0.0,
                    1.0,
                ).mean(axis=0)
                A_val[1:], D_val[1:] = u_vA, u_vD
                A_pop[1:], D_pop[1:] = u_pA, u_pD
            else:
                for mask in range(1, 256):
                    cols = [g for g in range(N_GROUPS) if (mask >> g) & 1]
                    p_val, p_pop = fit_predict_subset(
                        family=family,
                        X_fit=X_fit_s[:, cols],
                        y_fit=y_fit,
                        X_val=X_val_s[:, cols],
                        X_tst=X_pop_s[:, cols],
                        is_clf=False,
                        classes=np.array([]),
                    )
                    uv_a = row_utilities(
                        p_val[:N_VAL_PER_COHORT], y_vA, False, np.array([]), fit_var
                    )
                    uv_d = row_utilities(
                        p_val[N_VAL_PER_COHORT:], y_vD, False, np.array([]), fit_var
                    )
                    up_a = row_utilities(
                        p_pop[:N_POP_PER_COHORT], y_pA, False, np.array([]), fit_var
                    )
                    up_d = row_utilities(
                        p_pop[N_POP_PER_COHORT:], y_pD, False, np.array([]), fit_var
                    )
                    A_val[mask], D_val[mask] = float(uv_a.mean()), float(uv_d.mean())
                    A_pop[mask], D_pop[mask] = float(up_a.mean()), float(up_d.mean())

            # Strictly lock decisions and menus on validation before scoring population tables
            val_seg = solve_segment(A_val, D_val, n=N_GROUPS, r=2)
            menus = freeze_menus(A_val, D_val, n=N_GROUPS, r=2)
            nom_lock = select_r2_nominees(A_val, D_val, val_seg["risks"], n=N_GROUPS)

            pop_eval = evaluate_menus_fast(menus, A_pop, D_pop, n=N_GROUPS, r=2)
            pop_matrices = {
                "Rv": {d: r["oracle"] for d, r in pop_eval.items()},
                "Fixed": {d: r["fixed"] for d, r in pop_eval.items()},
                "L": {d: r["policy"] for d, r in pop_eval.items()},
            }
            scored = score_r2_nominees(nom_lock["nominees"], pop_matrices, n=N_GROUPS)

            u_empty = 0.5 * float(A_pop[0] + D_pop[0])
            u_full = 0.5 * float(A_pop[255] + D_pop[255])
            for metric_key, m_vals in scored.items():
                out_rows.append(
                    {
                        "sim": "B_nonlinear_rho090",
                        "family": family,
                        "rho": rho,
                        "seed": seed,
                        "lambda_N": lam_N if family == "linear" else float("nan"),
                        "u_empty_pop": u_empty,
                        "u_full_pop": u_full,
                        "delta_u_pop": u_full - u_empty,
                        "certified_g_ge_cI": nom_lock["profile"]["certified_g_ge_cI"],
                        "picked_outside_I": nom_lock["picked_outside_I"],
                        "metric": metric_key,
                        **{m: m_vals[m] for m in CORE_NOMINATION_METHODS},
                    }
                )
        return out_rows


def summarize_simulation(
    seed_rows: list[dict[str, Any]], out_dir: Path, prefix: str
) -> None:
    """Aggregate seed-level simulation rows into means, Student-t 95% CIs, and paired contrasts."""
    _write_csv(out_dir / f"{prefix}_seeds.csv", seed_rows)

    keys = sorted({(r["family"], r["rho"], r["metric"]) for r in seed_rows})
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    contrast_pairs = (
        ("all", "initial"),
        ("restricted", "initial"),
        ("all", "restricted"),
        ("all", "mean"),
        ("all", "center"),
    )

    for fam, rho, metric in keys:
        blk = sorted(
            [
                r
                for r in seed_rows
                if (r["family"], r["rho"], r["metric"]) == (fam, rho, metric)
            ],
            key=lambda x: x["seed"],
        )
        u0 = float(fmean(r["u_empty_pop"] for r in blk))
        uN = float(fmean(r["u_full_pop"] for r in blk))
        du = float(fmean(r["delta_u_pop"] for r in blk))
        cert_rate = float(fmean(r["certified_g_ge_cI"] for r in blk))
        out_rate = float(fmean(r["picked_outside_I"] for r in blk))

        for m in CORE_NOMINATION_METHODS:
            st = _student_ci([r[m] for r in blk])
            summary_rows.append(
                {
                    "family": fam,
                    "rho": rho,
                    "metric": metric,
                    "method": m,
                    "n_seeds": len(blk),
                    "u_empty_pop": u0,
                    "u_full_pop": uN,
                    "delta_u_pop": du,
                    "certified_g_ge_cI_rate": cert_rate,
                    "picked_outside_I_rate": out_rate,
                    **st,
                }
            )

        for left, right in contrast_pairs:
            diffs = [r[left] - r[right] for r in blk]
            st = _student_ci(diffs)
            contrast_rows.append(
                {
                    "family": fam,
                    "rho": rho,
                    "metric": metric,
                    "left": left,
                    "right": right,
                    "n_seeds": len(blk),
                    "delta": st["mean"],
                    "se": st["se"],
                    "low": st["low"],
                    "high": st["high"],
                    "wins": sum(d < -EPS for d in diffs),
                    "ties": sum(abs(d) <= EPS for d in diffs),
                    "losses": sum(d > EPS for d in diffs),
                }
            )

    _write_csv(out_dir / f"{prefix}_summary.csv", summary_rows)
    _write_csv(out_dir / f"{prefix}_contrasts.csv", contrast_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--n-seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        help="Number of paired random seeds (default: 500; use e.g. 10 for smoke test).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes across seeds.",
    )
    ap.add_argument(
        "--which",
        choices=("all", "simA", "simB"),
        default="all",
        help="Run both simulations or only Simulation A / Simulation B.",
    )
    ap.add_argument("--out", type=Path, default=SIMULATIONS_DIR)
    args = ap.parse_args()

    seeds = list(range(SEED_START, SEED_START + args.n_seeds))
    args.out.mkdir(parents=True, exist_ok=True)

    if args.which in ("all", "simA"):
        t0 = perf_counter()
        print(
            f"Running Simulation A (Gaussian linear sweep, {len(RHO_GRID)} rhos x {len(seeds)} seeds)...",
            flush=True,
        )
        nested_a = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(_sim_a_with_references)(s) for s in seeds
        )
        rows_a = [r for sub, _ in nested_a for r in sub]
        summarize_simulation(rows_a, args.out, "simA")
        references = summarize_references(r for _, sub in nested_a for r in sub)
        _write_csv(args.out / "simA_reference_summary.csv", references)
        print(f"Simulation A finished in {perf_counter() - t0:.2f}s.", flush=True)

    if args.which in ("all", "simB"):
        t0 = perf_counter()
        print(
            f"Running Simulation B (Nonlinear substitutes rho={SIM_B_RHO}, 3 families x {len(seeds)} seeds)...",
            flush=True,
        )
        nested_b = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(run_sim_b_seed)(s, SIM_B_RHO) for s in seeds
        )
        rows_b = [r for sub in nested_b for r in sub]
        summarize_simulation(rows_b, args.out, "simB")
        print(f"Simulation B finished in {perf_counter() - t0:.2f}s.", flush=True)

    # Write manifest hash of all Stage 3 outputs
    manifest = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.out.glob("*.csv"))
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Stage 3 complete. Outputs in {args.out}", flush=True)


if __name__ == "__main__":
    main()
