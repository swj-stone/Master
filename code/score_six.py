"""Score every fixed deletion on the locked index panels. No model selection."""

import csv
import hashlib
import json
from time import perf_counter

# Import run_index first to set the numerical libraries' thread counts.
from run_index import DATASETS, N, OUT, Utility, load_data, panel, task_of
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from threadpoolctl import threadpool_limits

DEST = OUT.parent / "all_metrics"
FULL = (1 << N) - 1
TOL = 1e-12
FIELDS = (
    "dataset", "fold", "pair", "task", "auc", "accuracy", "precision", "recall",
    "f1", "balanced_accuracy", "positive_f1", "rmse", "mae", "r2",
    "positive_precision", "positive_recall", "average_precision",
)


def metrics(model, values, y):
    if not np.isfinite(values).all():
        raise ArithmeticError("non-finite predictions")
    if model.task == "regression":
        pred = values[:, 0]
        return dict(
            rmse=root_mean_squared_error(y, pred),
            mae=mean_absolute_error(y, pred),
            r2=r2_score(y, pred),
        )

    labels = np.unique(model.parts["fit"][1])
    if not np.array_equal(labels, np.unique(y)):
        raise ValueError("test and fit class sets differ")
    binary = model.task == "binary"
    pred = labels[(values[:, 0] >= 0.5).astype(int) if binary else values.argmax(axis=1)]
    # Rank raw class scores separately. Multiclass ridge scores need not sum to one.
    indicator = y[:, None] == model.labels
    auc = np.mean([roc_auc_score(a, b) for a, b in zip(indicator.T, values.T, strict=True)])
    ap = average_precision_score(indicator, values, average="macro")
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    result = dict(
        auc=auc,
        accuracy=accuracy_score(y, pred),
        precision=p.mean(),
        recall=r.mean(),
        f1=f.mean(),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        average_precision=ap,
    )
    if binary:
        result.update(positive_f1=f[1], positive_precision=p[1], positive_recall=r[1])
    return result


def score_fold(name, data, fold, folds_digest):
    folder = OUT / name / str(fold)
    raw = (folder / "plan.json").read_bytes()
    plan = json.loads(raw)
    ref = json.loads((folder / "outcomes.json").read_bytes())
    parts, groups, labels = panel(name, data, fold)
    if (
        hashlib.sha256(raw).hexdigest() != ref["plan_sha256"]
        or plan["dataset"] != name or plan["fold"] != fold
        or plan["folds_sha256"] != folds_digest
        or plan["groups"] != groups or plan["labels"] != labels or len(groups) != N
    ):
        raise ValueError(f"locked plan mismatch for {name} fold {fold}")
    pairs = sorted(row["pair"] for row in plan["pairs"])
    if pairs != [m for m in range(1, FULL + 1) if m.bit_count() == 2]:
        raise ValueError("pair list differs from the complete set of two-feature deletions")

    task = task_of(name)
    start = perf_counter()
    model = Utility(parts, groups, task, "ridge")
    discovery = {m: model.score("discovery", m) for m in range(1, FULL + 1)}
    elapsed = perf_counter() - start
    discovery_diff = max(abs(u - plan["scores"][str(m)]) for m, u in discovery.items())
    x, y, _ = parts["test"]
    rows, errors = [], []
    for pair in [0] + pairs:
        mask = FULL ^ pair
        scores = metrics(model, model._predict(x, mask), y)
        if not all(np.isfinite(v) for v in scores.values()):
            raise ArithmeticError("non-finite test metric")
        u = scores["r2" if task == "regression" else "auc"]
        errors.append(abs(u - ref["test"][str(mask)]))
        rows.append(dict(dataset=name, fold=fold, pair=pair, task=task, **scores))
    if not (max(errors) <= TOL and discovery_diff <= TOL):
        raise ArithmeticError(f"archived utility mismatch for {name} fold {fold}")
    check = dict(
        dataset=name, fold=fold, shared_seconds=elapsed, test_rows=len(y),
        max_abs_test_error=max(errors), max_abs_discovery_error=discovery_diff,
        positive_label=model.labels[0].item() if task == "binary" else None,
        plan_sha256=ref["plan_sha256"],
    )
    return rows, check


def main():
    records, checks = [], []
    with threadpool_limits(limits=1):
        for name in DATASETS:
            data = load_data(name)
            digest = hashlib.sha256(data[2].astype("uint8").tobytes()).hexdigest()
            for f in range(5):
                rows, check = score_fold(name, data, f, digest)
                records.extend(rows)
                checks.append(check)
            print("verified", name, flush=True)
    if len(checks) != 50 or len(records) != 1450:
        raise ValueError("incomplete index replay")
    summary = dict(
        test_comparisons=len(records),
        discovery_comparisons=len(checks) * FULL,
        max_abs_test_error=max(c["max_abs_test_error"] for c in checks),
        max_abs_discovery_error=max(c["max_abs_discovery_error"] for c in checks),
        tolerance=TOL,
        pair="Deleted group bit mask. Zero keeps all eight groups.",
        model="Ridge fitted on fit rows only. Fixed panel and split checked against each plan.",
        classification=(
            "Binary score >= 0.5 predicts the larger training label. Multiclass uses argmax "
            "in ascending label order. Precision, recall and F1 are macro means with zero "
            "for undefined values. AUC and average precision use raw positive scores for "
            "binary and macro one-vs-rest scores for multiclass. Blank means inapplicable."
        ),
        regression="RMSE and MAE use original response units.",
        timing=(
            "One process with numerical thread pools limited to one. shared_seconds is "
            "wall time per fold for ridge initialization, fitting and discovery scoring "
            "of 255 nonempty masks. Excludes data preparation, selection and test scoring."
        ),
        shared_seconds=sum(c["shared_seconds"] for c in checks),
        folds=checks,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    (DEST / "prediction_checks.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(len(records), "rows, max test discrepancy", summary["max_abs_test_error"])


if __name__ == "__main__":
    main()
