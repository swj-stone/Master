"""Unified dataset pool, paired cohort splits, feature grouping, and three predictor families.

Implements Section 1 & Section 2 of the refactored two-stage empirical protocol:
  1. 14 unified candidate real tasks loaded from local verified mirrors in `data/`,
     with fixed 1:4 stratified undersampling on `credit_card_fraud` prior to 5-fold splitting.
  2. Strict cross-model paired locks per (task, fold): identical 2-fit / 2-val / 1-test row splits,
     fit-only standardization, fit-only response variance, fit-only PC1 median cohort cut (+ matched
     Random control), and fit-only 8-group recursive correlation clustering (+ inter-group CCA stats).
  3. Three predictor families (`linear`, `cart`, `lgbm`) with strictly aligned empty-set priors
     (mask = 0) and unified sample-level utilities in [0, 1].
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
    os.environ.setdefault(_env_key, "1")

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.linalg.lapack import dposv
from sklearn import datasets as sk_datasets
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import yaml

from experiment.benchmarks import cohort_models, cohort_weights, panels
from experiment.paths import ROOT

FAMILIES = ("linear", "cart", "lgbm")
SEED = 731
N_FOLDS = 5
N_GROUPS = 8
LINEAR_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0)

RAW_SIX = (
    "spambase",
    "madelon",
    "isolet",
    "gisette",
    "credit_card_fraud",
    "abalone",
)
SKLEARN_FOUR = ("breast_cancer", "wine", "diabetes", "digits")
STATSMODELS_FOUR = {
    "anes96": (
        "binary",
        "36e55a0d7ca0c86304c1868d4201f302d2042dc078ba9d748b6e98f6ddbd5267",
    ),
    "fair": (
        "binary",
        "102c76c3febbbe898e0fd203e2d5f8e1cdecd53875d56912eca351c8b865bde8",
    ),
    "randhie": (
        "regression",
        "7ee0d2dea0ca8ecfcfbb02c31d63a88abe632318f5a110d638d6a035f4827f91",
    ),
    "star98": (
        "regression",
        "b8123702bf990a01d9d4984e5e0449d3ea9aaa420d04cafb039d85b10a272cf1",
    ),
}

ALL_TASKS = (
    "abalone",
    "anes96",
    "breast_cancer",
    "credit_card_fraud",
    "diabetes",
    "digits",
    "fair",
    "gisette",
    "isolet",
    "madelon",
    "randhie",
    "spambase",
    "star98",
    "wine",
)

DISPLAY_NAMES = {
    "abalone": "Abalone",
    "anes96": "ANES96",
    "breast_cancer": "Breast Cancer",
    "credit_card_fraud": "Fraud (1:4)",
    "diabetes": "Diabetes",
    "digits": "Digits",
    "fair": "Fair",
    "gisette": "Gisette",
    "isolet": "ISOLET",
    "madelon": "Madelon",
    "randhie": "RAND HIE",
    "spambase": "Spambase",
    "star98": "STAR98",
    "wine": "Wine",
}


@dataclass(frozen=True)
class PreparedPanel:
    """Locked data matrices, cohort memberships, and 8-group mapping for one (task, fold)."""

    task_id: str
    fold_id: int
    task_type: str  # 'binary', 'multiclass', or 'regression'
    is_clf: bool
    n_total: int
    p_raw: int
    p_varying: int
    p_expanded: int
    X_fit: np.ndarray
    y_fit: np.ndarray
    fit_ids: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    val_ids: np.ndarray
    val_cohorts: dict[str, dict[str, np.ndarray]]
    X_tst: np.ndarray
    y_tst: np.ndarray
    tst_ids: np.ndarray
    tst_cohorts: dict[str, dict[str, np.ndarray]]
    classes: np.ndarray  # empty for regression, sorted unique fit classes for classification
    fit_prior: np.ndarray  # class frequency vector (K,) for clf, or 1-element mean array for reg
    fit_variance: float | None  # population variance (ddof=0) of y_fit for regression
    fit_median: float
    groups: list[list[int]]
    group_names: list[list[str]]
    group_stats: dict[str, Any]
    folds_sha256: str


def check_panel_alignment(panel: PreparedPanel, meta: dict[str, Any]) -> None:
    """Prevent attribution on a different training split or group-to-bit mapping."""
    mismatches = []
    if panel.folds_sha256 != meta["folds_sha256"]:
        mismatches.append("fold assignments")
    if panel.group_names != meta["group_names"]:
        mismatches.append("feature groups")
    if not np.isclose(panel.fit_median, meta["fit_median"], rtol=1e-9, atol=1e-8):
        mismatches.append("cohort cutoff")
    if mismatches:
        raise ValueError(
            f"{panel.task_id} fold {panel.fold_id} differs from cached scores in "
            f"{', '.join(mismatches)}. Check requirements.txt and the input data, "
            "then run python -m experiment all --overwrite to refresh the scores."
        )


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def task_type_of(name: str) -> str:
    if name not in ALL_TASKS:
        raise ValueError(f"Unknown task: {name}")
    if name in ("abalone", "diabetes", "randhie", "star98"):
        return "regression"
    if name in ("digits", "isolet", "wine"):
        return "multiclass"
    return "binary"


def load_unified_task(
    name: str, fraud_neg_ratio: int = 4
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load any of the 14 candidate benchmarks with deterministic 5-fold assignment."""
    if name not in ALL_TASKS:
        raise ValueError(f"Unsupported task: {name}")
    ttype = task_type_of(name)
    is_reg = ttype == "regression"
    sampling_note = "full"
    raw_rows_before_sampling = None

    if name in RAW_SIX:
        cfg_path = ROOT / "configs" / f"{name}.yaml"
        spec = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["dataset"]
        csv_path = ROOT / spec["raw_path"]
        if _sha256_file(csv_path) != spec["raw_sha256"]:
            raise ValueError(f"SHA-256 mismatch on raw dataset: {csv_path}")
        df = pd.read_csv(csv_path)
        y = pd.to_numeric(df.pop(spec["target"])).to_numpy()
        raw_rows_before_sampling = int(len(y))

        if name == "credit_card_fraud" and fraud_neg_ratio > 0:
            pos_idx = np.flatnonzero(y == 1)
            neg_idx = np.flatnonzero(y == 0)
            n_neg_keep = min(len(neg_idx), int(fraud_neg_ratio) * len(pos_idx))
            rng = np.random.default_rng(SEED)
            chosen_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)
            keep_rows = np.sort(np.concatenate([pos_idx, chosen_neg]))
            df = df.iloc[keep_rows].reset_index(drop=True)
            y = y[keep_rows]
            sampling_note = f"stratified_1_to_{fraud_neg_ratio}"

        X = df

    elif name in SKLEARN_FOUR:
        loaders = {
            "breast_cancer": sk_datasets.load_breast_cancer,
            "wine": sk_datasets.load_wine,
            "diabetes": lambda: sk_datasets.load_diabetes(scaled=False),
            "digits": sk_datasets.load_digits,
        }
        bunch = loaders[name]()
        X = pd.DataFrame(bunch.data, columns=list(map(str, bunch.feature_names)))
        y = np.asarray(bunch.target)
        raw_rows_before_sampling = int(len(y))

    elif name in STATSMODELS_FOUR:
        _, expected_sha = STATSMODELS_FOUR[name]
        csv_path = ROOT / "data" / "statsmodels" / "datasets" / name / f"{name}.csv"
        raw_bytes = csv_path.read_bytes()
        if _sha256_bytes(raw_bytes) != expected_sha:
            raise ValueError(f"SHA-256 mismatch for statsmodels mirror: {csv_path}")
        if name == "anes96":
            df = pd.read_csv(csv_path, sep="\t", quotechar="'")
            y = df.pop("vote").to_numpy()
            X = df
        elif name == "fair":
            df = pd.read_csv(csv_path)
            y = (df.pop("affairs") > 0).astype(int).to_numpy()
            X = df
        elif name == "randhie":
            df = pd.read_csv(csv_path)
            y = df.pop("mdvis").to_numpy(dtype=float)
            X = df
        else:  # star98
            df = pd.read_csv(csv_path)
            y = (df["PR50M"] / df["MATHTOT"]).to_numpy(dtype=float)
            X = df.loc[:, "LOWINC":"PCTYRRND"].copy()
            if X.shape[1] != 12:
                raise ValueError("Unexpected predictor count in star98")
        raw_rows_before_sampling = int(len(y))
    else:
        raise ValueError(f"Unhandled task: {name}")

    if not np.isfinite(y).all():
        raise ValueError(f"Non-finite target values in {name}")

    folds = panels._folds(X, y, is_reg)
    for f in range(N_FOLDS):
        sub_y = y[folds == f]
        if len(sub_y) == 0:
            raise ValueError(f"Empty fold {f} in {name}")
        if not is_reg and len(np.unique(sub_y)) != len(np.unique(y)):
            raise ValueError(f"Missing class in {name} fold {f}")

    info = {
        "raw_rows_before_sampling": raw_rows_before_sampling,
        "n_total": int(len(y)),
        "p_raw": int(X.shape[1]),
        "sampling": sampling_note,
    }
    return X, y, folds, info


def _group_correlation_diagnostics(
    X_fit: np.ndarray, groups: list[list[int]]
) -> dict[str, Any]:
    """Compute group size stats, max cross-group |corr|, and max regularized CCA correlation."""
    sizes = [len(g) for g in groups]
    centered = X_fit - X_fit.mean(axis=0, keepdims=True)
    n_fit = centered.shape[0]
    norms = np.linalg.norm(centered, axis=0)
    safe_norms = np.where(norms > 0, norms, 1.0)
    unit = centered / safe_norms

    max_pairwise_corr = 0.0
    max_cca_corr = 0.0
    pair_cca = []

    # Orthonormal basis per group via thin SVD (capped to top-k singular vectors with reg floor
    # so high-dimensional groups like Gisette p_g ~ 610 do not yield trivial 1.0 finite-sample CCA).
    rank_cap = max(1, min(25, n_fit // 10))
    bases = []
    for g in groups:
        block = centered[:, g] / math.sqrt(max(1, n_fit))
        u, s, _ = np.linalg.svd(block, full_matrices=False)
        # Ridge-stabilized canonical weighting s / sqrt(s^2 + 1e-3)
        k = min(len(s), rank_cap)
        weights = s[:k] / np.sqrt(s[:k] ** 2 + 1e-3)
        bases.append(u[:, :k] * weights[None, :])

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            c_mat = np.abs(unit[:, groups[i]].T @ unit[:, groups[j]])
            pw = float(c_mat.max()) if c_mat.size else 0.0
            if pw > max_pairwise_corr:
                max_pairwise_corr = pw

            sv = np.linalg.svd(bases[i].T @ bases[j], compute_uv=False)
            cca_ij = float(min(1.0, sv[0])) if sv.size else 0.0
            pair_cca.append(cca_ij)
            if cca_ij > max_cca_corr:
                max_cca_corr = cca_ij

    return {
        "group_size_min": int(min(sizes)),
        "group_size_max": int(max(sizes)),
        "group_size_mean": float(np.mean(sizes)),
        "group_sizes": sizes,
        "max_cross_group_abs_corr": max_pairwise_corr,
        "max_inter_group_cca": max_cca_corr,
        "mean_inter_group_cca": float(np.mean(pair_cca)) if pair_cca else 0.0,
    }


def prepare_panel(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    fold: int,
) -> PreparedPanel:
    """Build the strictly locked cross-model panel for (name, fold)."""
    if fold not in range(N_FOLDS):
        raise ValueError(f"Invalid fold {fold}")
    ttype = task_type_of(name)
    is_clf = ttype != "regression"
    folds_hash = _sha256_bytes(folds.astype("uint8").tobytes())

    role = (folds - fold) % N_FOLDS
    idx = {
        "fit": np.flatnonzero(role >= 3),
        "discovery": np.flatnonzero(role == 2),
        "gate": np.flatnonzero(role == 1),
        "test": np.flatnonzero(role == 0),
    }
    fit_ix = idx["fit"]
    raw_train = X.iloc[fit_ix].to_numpy(dtype=np.float64)
    keep = np.flatnonzero(np.ptp(raw_train, axis=0) > 0)
    if len(keep) < N_GROUPS:
        raise ValueError(
            f"{name} fold {fold}: fewer than {N_GROUPS} varying features ({len(keep)})"
        )
    labels = [str(X.columns[c]) for c in keep]

    expanded, units = [], []
    cursor = 0
    for col in keep:
        arr = X.iloc[:, [col]].to_numpy(dtype=np.float64)
        if name == "abalone" and X.columns[col] == "Sex":
            enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            arr = enc.fit(arr[fit_ix]).transform(arr)
        expanded.append(arr)
        units.append(list(range(cursor, cursor + arr.shape[1])))
        cursor += arr.shape[1]

    design_all = np.hstack(expanded)
    scaler = StandardScaler().fit(design_all[fit_ix])
    parts = {
        k: (scaler.transform(design_all[ix]), y[ix], ix) for k, ix in idx.items()
    }

    X_fit, y_fit, fit_ids = parts["fit"]
    center = X_fit.mean(axis=0)
    centered_fit = X_fit - center
    gram = centered_fit.T @ centered_fit
    nodes, _ = cohort_models.clustered(gram, units)
    groups = [[c for u in node for c in units[u]] for node in nodes]
    group_names = [[labels[u] for u in node] for node in nodes]

    z_map, _ = cohort_models.projections(parts, gram, center)
    fit_median = float(np.median(z_map["fit"]))

    X_val = np.vstack([parts["discovery"][0], parts["gate"][0]])
    y_val = np.concatenate([parts["discovery"][1], parts["gate"][1]])
    val_ids = np.concatenate([parts["discovery"][2], parts["gate"][2]])
    val_z = np.concatenate([z_map["discovery"], z_map["gate"]])

    X_tst, y_tst, tst_ids = parts["test"]
    tst_z = z_map["test"]

    if np.intersect1d(fit_ids, val_ids).size or np.intersect1d(fit_ids, tst_ids).size or np.intersect1d(val_ids, tst_ids).size:
        raise ValueError("Data leakage detected across fit/val/test splits")

    val_splits, _ = cohort_weights.memberships(
        name, fold, "validation", val_ids, val_z, fit_median
    )
    tst_splits, _ = cohort_weights.memberships(
        name, fold, "test", tst_ids, tst_z, fit_median
    )

    val_cohorts = {
        reg: {"A": np.flatnonzero(mask), "D": np.flatnonzero(~mask)}
        for reg, mask in val_splits.items()
    }
    tst_cohorts = {
        reg: {"A": np.flatnonzero(mask), "D": np.flatnonzero(~mask)}
        for reg, mask in tst_splits.items()
    }

    if is_clf:
        classes = np.unique(y_fit)
        if len(classes) < 2:
            raise ValueError(f"{name} fold {fold}: fewer than 2 classes in fit")
        counts = np.array([(y_fit == c).sum() for c in classes], dtype=np.float64)
        fit_prior = counts / counts.sum()
        fit_variance = None
    else:
        classes = np.array([])
        fit_prior = np.array([float(np.mean(y_fit))], dtype=np.float64)
        fit_variance = float(np.var(y_fit, dtype=np.float64, ddof=0))
        if not (0.0 < fit_variance < np.inf):
            raise ValueError(f"{name} fold {fold}: invalid fit variance {fit_variance}")

    g_stats = _group_correlation_diagnostics(X_fit, groups)

    return PreparedPanel(
        task_id=name,
        fold_id=fold,
        task_type=ttype,
        is_clf=is_clf,
        n_total=int(len(y)),
        p_raw=int(X.shape[1]),
        p_varying=len(units),
        p_expanded=int(X_fit.shape[1]),
        X_fit=X_fit,
        y_fit=y_fit,
        fit_ids=fit_ids,
        X_val=X_val,
        y_val=y_val,
        val_ids=val_ids,
        val_cohorts=val_cohorts,
        X_tst=X_tst,
        y_tst=y_tst,
        tst_ids=tst_ids,
        tst_cohorts=tst_cohorts,
        classes=classes,
        fit_prior=fit_prior,
        fit_variance=fit_variance,
        fit_median=fit_median,
        groups=groups,
        group_names=group_names,
        group_stats=g_stats,
        folds_sha256=folds_hash,
    )


def row_utilities(
    pred: np.ndarray,
    y: np.ndarray,
    is_clf: bool,
    classes: np.ndarray,
    fit_variance: float | None,
) -> np.ndarray:
    """Sample-level utilities in [0, 1] satisfying linear cohort mixing u(t) = (1-t)A + tD."""
    if is_clf:
        # pred has shape (n_samples, K) in probability simplex Delta^{K-1}
        probs = np.asarray(pred, dtype=np.float64)
        target_idx = np.searchsorted(classes, y)
        diff = probs.copy()
        diff[np.arange(len(y)), target_idx] -= 1.0
        loss = 0.5 * np.einsum("ij,ij->i", diff, diff)
        return np.clip(1.0 - loss, 0.0, 1.0)
    else:
        yhat = np.asarray(pred, dtype=np.float64).ravel()
        assert fit_variance is not None and fit_variance > 0.0
        loss = np.minimum(np.square(y - yhat) / fit_variance, 1.0)
        return np.clip(1.0 - loss, 0.0, 1.0)


def score_empty_panel(
    panel: PreparedPanel,
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Strictly aligned empty-set (S = empty) scores across all predictor families."""
    if panel.is_clf:
        val_pred = np.broadcast_to(
            panel.fit_prior, (len(panel.y_val), len(panel.classes))
        )
        tst_pred = np.broadcast_to(
            panel.fit_prior, (len(panel.y_tst), len(panel.classes))
        )
    else:
        val_pred = np.full(len(panel.y_val), panel.fit_prior[0], dtype=np.float64)
        tst_pred = np.full(len(panel.y_tst), panel.fit_prior[0], dtype=np.float64)

    u_val = row_utilities(
        val_pred, panel.y_val, panel.is_clf, panel.classes, panel.fit_variance
    )
    u_tst = row_utilities(
        tst_pred, panel.y_tst, panel.is_clf, panel.classes, panel.fit_variance
    )
    val_out = {
        reg: (float(u_val[ix["A"]].mean()), float(u_val[ix["D"]].mean()))
        for reg, ix in panel.val_cohorts.items()
    }
    tst_out = {
        reg: (float(u_tst[ix["A"]].mean()), float(u_tst[ix["D"]].mean()))
        for reg, ix in panel.tst_cohorts.items()
    }
    return val_out, tst_out


def tune_linear_penalty(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    is_clf: bool,
    classes: np.ndarray,
    fit_variance: float | None,
    grid: tuple[float, ...] = LINEAR_GRID,
) -> float:
    """Select lambda_N in {1e-2, 1e-1, 1, 10, 100} via 3-fold inner CV on S = N (fit fold only)."""
    if is_clf:
        min_class_count = min(int((y_fit == c).sum()) for c in classes)
        n_splits = min(3, max(2, min_class_count))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(splitter.split(X_fit, y_fit))
    else:
        splitter = KFold(n_splits=3, shuffle=True, random_state=SEED)
        splits = list(splitter.split(X_fit))

    best_lam = 1.0
    best_score = -np.inf
    for lam in grid:
        fold_scores = []
        for tr_ix, va_ix in splits:
            X_tr, y_tr = X_fit[tr_ix], y_fit[tr_ix]
            X_va, y_va = X_fit[va_ix], y_fit[va_ix]
            if is_clf:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    clf = LogisticRegression(
                        C=1.0 / lam,
                        solver="lbfgs",
                        max_iter=500,
                        random_state=SEED,
                    )
                    clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_va)
                if len(clf.classes_) != len(classes):
                    aligned = np.zeros((len(X_va), len(classes)), dtype=np.float64)
                    pos = np.searchsorted(classes, clf.classes_)
                    aligned[:, pos] = probs
                    probs = aligned
                u = row_utilities(probs, y_va, True, classes, None)
            else:
                var_tr = float(np.var(y_tr, dtype=np.float64, ddof=0))
                denom = var_tr if var_tr > 0 else (fit_variance or 1.0)
                reg = Ridge(alpha=lam, fit_intercept=True)
                reg.fit(X_tr, y_tr)
                u = row_utilities(reg.predict(X_va), y_va, False, classes, denom)
            fold_scores.append(float(u.mean()))
        mean_u = float(np.mean(fold_scores))
        if mean_u > best_score + 1e-12:
            best_score = mean_u
            best_lam = float(lam)
    return best_lam


class FastScaledRidge:
    """Exact Ridge solver across all 255 subsets with subset scaling lambda_S = lambda_N * sqrt(p_S / p_N)."""

    def __init__(self, panel: PreparedPanel, lambda_full: float):
        self.panel = panel
        self.lambda_full = float(lambda_full)
        self.p_full = panel.X_fit.shape[1]
        self.x_mean = panel.X_fit.mean(axis=0)
        self.y_mean = float(panel.y_fit.mean())
        self.Xc = panel.X_fit - self.x_mean
        self.yc = (panel.y_fit - self.y_mean).astype(np.float64)[:, None]
        self.cross = self.Xc.T @ self.yc
        self.gram = self.Xc.T @ self.Xc
        self.kernels = None
        if self.p_full > len(self.Xc):
            self.kernels = [
                self.Xc[:, grp] @ self.Xc[:, grp].T for grp in panel.groups
            ]

    def predict_val_tst(self, mask: int) -> tuple[np.ndarray, np.ndarray]:
        used = [g for g in range(N_GROUPS) if (mask >> g) & 1]
        cols = [c for g in used for c in self.panel.groups[g]]
        lam_s = self.lambda_full * math.sqrt(len(cols) / self.p_full)

        if len(cols) <= len(self.Xc) or self.kernels is None:
            mat = self.gram[np.ix_(cols, cols)].copy()
            mat.flat[:: len(cols) + 1] += lam_s
            _, sol, status = dposv(mat.T, self.cross[cols], lower=1, overwrite_a=1, overwrite_b=0)
            if status != 0:
                reg = Ridge(alpha=lam_s, fit_intercept=True).fit(
                    self.panel.X_fit[:, cols], self.panel.y_fit
                )
                return reg.predict(self.panel.X_val[:, cols]), reg.predict(
                    self.panel.X_tst[:, cols]
                )
            beta = sol[:, 0]
        else:
            ker = self.kernels[used[0]].copy()
            for g in used[1:]:
                ker += self.kernels[g]
            ker.flat[:: len(ker) + 1] += lam_s
            _, alpha, status = dposv(ker.T, self.yc, lower=1, overwrite_a=1, overwrite_b=0)
            if status != 0:
                reg = Ridge(alpha=lam_s, fit_intercept=True).fit(
                    self.panel.X_fit[:, cols], self.panel.y_fit
                )
                return reg.predict(self.panel.X_val[:, cols]), reg.predict(
                    self.panel.X_tst[:, cols]
                )
            beta = (self.Xc[:, cols].T @ alpha)[:, 0]

        intercept = self.y_mean - float(self.x_mean[cols] @ beta)
        pred_val = self.panel.X_val[:, cols] @ beta + intercept
        pred_tst = self.panel.X_tst[:, cols] @ beta + intercept
        return pred_val, pred_tst


def fit_predict_subset(
    family: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    X_tst: np.ndarray,
    is_clf: bool,
    classes: np.ndarray,
    lambda_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one predictor family on a specific feature-subset matrix and return (pred_val, pred_tst)."""
    n_fit, p_sub = X_fit.shape
    min_leaf = max(5, math.ceil(0.03 * n_fit))

    if family == "linear":
        if is_clf:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(
                    C=1.0 / max(lambda_s, 1e-12),
                    solver="lbfgs",
                    max_iter=500,
                    random_state=SEED,
                )
                clf.fit(X_fit, y_fit)
            p_val = clf.predict_proba(X_val)
            p_tst = clf.predict_proba(X_tst)
            if len(clf.classes_) != len(classes):
                pos = np.searchsorted(classes, clf.classes_)
                av = np.zeros((len(X_val), len(classes)), dtype=np.float64)
                at = np.zeros((len(X_tst), len(classes)), dtype=np.float64)
                av[:, pos] = p_val
                at[:, pos] = p_tst
                p_val, p_tst = av, at
            return p_val, p_tst
        else:
            reg = Ridge(alpha=lambda_s, fit_intercept=True)
            reg.fit(X_fit, y_fit)
            return reg.predict(X_val), reg.predict(X_tst)

    elif family == "cart":
        if is_clf:
            clf = DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=min_leaf,
                random_state=SEED,
            )
            clf.fit(X_fit, y_fit)
            # Exact raw-count Laplace leaf smoothing: (c_k + 0.5) / (sum_j c_j + 0.5 * K)
            K = len(classes)
            y_idx = np.searchsorted(classes, y_fit)
            leaf_fit = clf.apply(X_fit)
            counts = np.zeros((clf.tree_.node_count, K), dtype=np.float64)
            np.add.at(counts, (leaf_fit, y_idx), 1.0)
            leaf_probs = (counts + 0.5) / (
                counts.sum(axis=1, keepdims=True) + 0.5 * K
            )
            return leaf_probs[clf.apply(X_val)], leaf_probs[clf.apply(X_tst)]
        else:
            reg = DecisionTreeRegressor(
                max_depth=4,
                min_samples_leaf=min_leaf,
                random_state=SEED,
            )
            reg.fit(X_fit, y_fit)
            return reg.predict(X_val), reg.predict(X_tst)

    elif family == "lgbm":
        import lightgbm as lgb

        common_kw = dict(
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
        if p_sub > 128:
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
                p_val = np.asarray(clf.predict_proba(X_val), dtype=np.float64)
                p_tst = np.asarray(clf.predict_proba(X_tst), dtype=np.float64)
            return p_val, p_tst
        else:
            reg = lgb.LGBMRegressor(objective="regression", **common_kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reg.fit(X_fit, y_fit)
                p_val = np.asarray(reg.predict(X_val), dtype=np.float64)
                p_tst = np.asarray(reg.predict(X_tst), dtype=np.float64)
            return p_val, p_tst

    else:
        raise ValueError(f"Unknown predictor family: {family}")
