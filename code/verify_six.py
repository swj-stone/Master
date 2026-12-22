"""Verify choices, tie means, front metrics and stability from fixed-size records."""

import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1] / "analysis"
DEST = ROOT / "all_metrics"
TASKS = (
    "spambase",
    "madelon",
    "isolet",
    "gisette",
    "credit_card_fraud",
    "abalone",
    "breast_cancer",
    "diabetes",
    "wine",
    "digits",
)
REG = {"abalone", "diabetes"}
MULTI = {"isolet", "wine", "digits"}
CLS = {
    "auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "average_precision",
}
POS = {"positive_precision", "positive_recall", "positive_f1"}
PRED = CLS | POS | {"rmse", "mae", "r2"}
TOL = 1e-12
DELETE = [0] + [m for m in range(256) if m.bit_count() == 2]
COUNTS, ERROR = Counter(), Counter()


def require(ok, *where):
    if not ok:
        raise ValueError(where)


def same(field, saved, replayed, *info):
    gap = abs(float(saved) - float(replayed))
    require(gap <= TOL, field, info, saved, replayed)
    COUNTS[field] += 1
    ERROR[field] = max(ERROR[field], gap)


def csv_rows(name, keys):
    rows = {}
    with (DEST / name).open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            k = tuple(
                int(row[key]) if key in ("pair", "fold") else row[key] for key in keys
            )
            require(k not in rows, name, k)
            rows[k] = row
    return rows


def read_json(name):
    records = json.loads((DEST / name).read_bytes())
    result = {(r["dataset"], r["fold"]): r for r in records}
    require(
        len(result) == len(records) == 50
        and set(result) == set(product(TASKS, range(5))),
        name,
    )
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_rotation(name, f, order, choice, orders_digest):
    folder = ROOT / "index" / name / str(f)
    plan = json.loads((folder / "plan.json").read_bytes())
    outcome = json.loads((folder / "outcomes.json").read_bytes())
    require(
        sha(folder / "plan.json") == choice["plan_sha256"] == outcome["plan_sha256"],
        name,
        f,
    )
    require(choice["orders_sha256"] == orders_digest, name, f)
    require(
        order["labels"] == choice["labels"] == plan["labels"]
        and len(set(plan["labels"])) == 8,
        name,
        f,
    )
    selected = {method: sorted(ds) for method, ds in plan["selected"].items()}
    require(len(selected) == 11 and len(order["orders"]) == 9, name, f)
    for method, ranking in order["orders"].items():
        require(sorted(ranking) == list(range(8)), method)
        selected[method] = [255 - sum(1 << i for i in ranking[:6])]
    x = [plan["scores"][str(s)] for s in range(256)]
    y = [outcome["test"][str(s)] for s in range(256)]
    peak = max(x[255 - d] for d in DELETE[1:])
    selected["best6"] = [d for d in DELETE[1:] if peak - x[255 - d] <= TOL]
    selected["full"] = [0]
    require(
        len(selected) == 22
        and selected == {m: sorted(v) for m, v in choice["selected"].items()},
        name,
        f,
    )
    require(selected["random"] == DELETE[1:], name, f)
    COUNTS["choices"] += len(selected)
    return plan["labels"], selected, x, y


def clipped(v):
    return min(1, max(0, v))


def pareto(scores, d):
    candidates = [s for s in range(256) if not d & s]
    best = [
        max(
            (s for s in candidates if s.bit_count() <= j),
            key=lambda s: (clipped(scores[s]), -s.bit_count(), -s),
        )
        for j in range(9)
    ]
    return sorted(set(best))


def area(scores, front):
    return math.fsum(
        (1 / 8 if j < 8 else 0.1)
        * (0.1 + max(clipped(scores[s]) for s in front if s.bit_count() <= j))
        for j in range(9)
    )


def igd(y, reference, drawn):
    def distance(a, b):
        size_excess = max(0, a.bit_count() - b.bit_count()) / 8
        shortfall = max(0, clipped(y[b]) - clipped(y[a]))
        return math.hypot(size_excess, shortfall)

    return fmean(min(distance(a, b) for a in drawn) for b in reference)


def mean(rows):
    return {k: fmean(row[k] for row in rows if k in row) for k in set().union(*rows)}


def pair_records(name, f, x, y, predictions):
    expected = (
        {"rmse", "mae", "r2"} if name in REG else CLS if name in MULTI else CLS | POS
    )
    reference = pareto(y, 0)
    base = pareto(x, 0)
    result = {}
    for d in DELETE:
        p = predictions[name, f, d]
        row = {k: float(p[k]) for k in PRED if p[k] != ""}
        require(
            set(row) == expected and all(math.isfinite(a) for a in row.values()),
            name,
            f,
            d,
        )
        same(
            "archived_test", row["r2" if name in REG else "auc"], y[255 - d], name, f, d
        )
        if name not in REG:
            same(
                "balanced_accuracy", row["balanced_accuracy"], row["recall"], name, f, d
            )
        fixed = pareto(x, d)
        change = y[255 - d] - y[255]
        row.update(
            igd_plus=igd(y, reference, fixed),
            retained=8 - d.bit_count(),
            fixed_hv=area(y, fixed),
            realized=area(y, base) - area(y, fixed),
            changed_test_utility=change,
            utility_breach=change < (-0.01 if name in REG else -0.005),
            identical=base == fixed,
            front_size=len(fixed),
            diagnostic=area(y, reference) - area(y, pareto(y, d)),
            discovery=area(x, base) - area(x, fixed),
        )
        row["zero_loss"] = row["discovery"] <= TOL
        if name in REG:
            for k in ("rmse", "mae"):
                row[k + "_ratio"] = row[k] / float(predictions[name, f, 0][k])
        result[d] = row
    return result


def jaccard(sets):
    # Each rotation pair gets equal weight even when tie counts differ.
    def coefficient(a, b):
        return len(a & b) / len(a | b) if a or b else 1.0

    return fmean(
        fmean(coefficient(a, b) for a, b in product(left, right))
        for left, right in combinations(sets, 2)
    )


def replay():
    predictions = csv_rows("predictions.csv", ("dataset", "fold", "pair"))
    require(len(predictions) == 1450, "predictions.csv")
    orders = read_json("orders.json")
    choices = read_json("choices.json")
    digest = sha(DEST / "orders.json")
    methods = sorted(choices["spambase", 0]["selected"])
    folds, by_task = {}, {}
    for name in TASKS:
        keep = {m: [] for m in methods}
        drop = {m: [] for m in methods}
        for f in range(5):
            labels, selected, x, y = get_rotation(
                name, f, orders[name, f], choices[name, f], digest
            )
            pairs = pair_records(name, f, x, y, predictions)
            for m in methods:
                ties = selected[m]
                row = mean([pairs[d] for d in ties])
                row["ties"] = len(ties)
                folds[name, f, m] = row
                removed = [
                    {label for i, label in enumerate(labels) if d & (1 << i)}
                    for d in ties
                ]
                drop[m].append(removed)
                keep[m].append([set(labels) - s for s in removed])
        for m in methods:
            row = mean([folds[name, f, m] for f in range(5)])
            row["jaccard"] = jaccard(keep[m])
            row["panel_jaccard"] = jaccard(keep["full"])
            if m != "full":
                row["removed_jaccard"] = jaccard(drop[m])
            by_task[name, m] = row
    macro = {}
    for m in methods:
        row = mean([by_task[name, m] for name in TASKS])
        for field in ("rmse", "mae", "changed_test_utility"):
            row.pop(field)
        for name in REG:
            for field in ("rmse", "mae", "r2"):
                row[name + "_" + field] = by_task[name, m][field]
        macro[m,] = row
    return folds, by_task, macro, predictions


def check_csv(filename, keys, replayed):
    csv_data = csv_rows(filename, keys)
    require(set(replayed) == set(csv_data), filename)
    for key, row in replayed.items():
        saved = csv_data[key]
        if "task" in saved:
            require(
                saved["task"]
                == (
                    "regression"
                    if key[0] in REG
                    else "multiclass"
                    if key[0] in MULTI
                    else "binary"
                ),
                key,
            )
        fields = {
            k for k, v in saved.items() if k not in keys and k != "task" and v != ""
        }
        require(fields == set(row), key, fields ^ set(row))
        for field, value in row.items():
            same(filename, saved[field], value, field, key)
            if field in ("igd_plus", "jaccard", "removed_jaccard", "panel_jaccard"):
                same(field, saved[field], value, key)


def prediction_spot_checks(predictions):
    """Use augmented least squares and direct contingency counts on three panels."""
    import numpy as np
    from bench_data import load_data

    def classification(truth, classes, scores):
        binary = len(classes) == 2
        hard = classes[
            (scores[:, 0] >= 0.5).astype(int) if binary else scores.argmax(axis=1)
        ]
        confusion = []
        for c in classes:
            tp = int(((hard == c) & (truth == c)).sum())
            proposed, actual = int((hard == c).sum()), int((truth == c).sum())
            confusion.append(
                dict(
                    precision=tp / max(proposed, 1),
                    recall=tp / actual,
                    f1=2 * tp / (proposed + actual),
                )
            )
        result = mean(confusion)
        result.update(
            accuracy=float((hard == truth).mean()), balanced_accuracy=result["recall"]
        )
        if binary:
            result.update({"positive_" + k: v for k, v in confusion[-1].items()})
        aucs, aps = [], []
        for c, values in zip(classes[1:] if binary else classes, scores.T, strict=True):
            pos = values[truth == c]
            neg = values[truth != c]
            aucs.append(
                float((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean())
            )
            aps.append(fmean((pos >= cut).sum() / (values >= cut).sum() for cut in pos))
        result.update(auc=fmean(aucs), average_precision=fmean(aps))
        return result

    for name in ("breast_cancer", "wine", "diabetes"):
        plan = json.loads((ROOT / "index" / name / "0" / "plan.json").read_bytes())
        data, response, assignment = load_data(name)
        require(
            hashlib.sha256(assignment.astype("uint8").tobytes()).hexdigest()
            == plan["folds_sha256"],
            name,
        )
        design = data[plan["labels"]].to_numpy(dtype=float)
        fit, test = assignment >= 3, assignment == 0
        train_x = design[fit]
        design = (design - train_x.mean(0)) / train_x.std(0)
        train_y, truth = response[fit], response[test]
        if name in REG:
            target = train_y[:, None]
        else:
            classes = np.unique(train_y)
            modeled = classes if name in MULTI else classes[1:]
            target = (train_y[:, None] == modeled).astype(float)
        for d in DELETE:
            cols = [i for i in range(8) if not d & (1 << i)]
            x = np.column_stack((np.ones(len(design)), design[:, cols]))
            penalty = np.eye(x.shape[1])[1:]
            matrix = np.vstack((x[fit], penalty))
            rhs = np.vstack((target, np.zeros((len(cols), target.shape[1]))))
            pred = x[test] @ np.linalg.lstsq(matrix, rhs, rcond=None)[0]
            if name in REG:
                err = pred[:, 0] - truth
                metrics = dict(
                    mae=np.abs(err).mean(),
                    rmse=np.sqrt((err**2).mean()),
                    r2=1 - (err**2).sum() / ((truth - truth.mean()) ** 2).sum(),
                )
            else:
                metrics = classification(truth, classes, pred)
            for k, v in metrics.items():
                same("independent_" + name, predictions[name, 0, d][k], v, k, d)
            COUNTS["refitted_subsets"] += 1


def main():
    folds, by_task, macro, predictions = replay()
    check_csv("folds.csv", ("dataset", "fold", "method"), folds)
    check_csv("by_task.csv", ("dataset", "method"), by_task)
    check_csv("macro.csv", ("method",), macro)
    prediction_spot_checks(predictions)
    info = dict(
        verified=True,
        absolute_tolerance=TOL,
        choices="Reused archived index choices and fit/discovery orders. Independently reconstructed fixed-size choices.",
        predictions="Fold 0 of Breast Cancer, Wine and Diabetes. Refit all 29 retained masks by augmented least squares, check classification and regression metrics directly.",
        rotation_rows=len(folds),
        task_rows=len(by_task),
        method_rows=len(macro),
        counts=COUNTS,
        max_abs_error=ERROR,
        sha256={
            n: sha(DEST / n)
            for n in [
                "orders.json",
                "choices.json",
                "predictions.csv",
                "folds.csv",
                "by_task.csv",
                "macro.csv",
            ]
        },
    )
    (DEST / "verified.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(COUNTS)
    print(ERROR)


if __name__ == "__main__":
    main()
