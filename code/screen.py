"""One fold, one screen, no test data evaluation. Example: python code/screen.py madelon."""

import argparse
import json
import time
from pathlib import Path

from benchmark import PARAMS, ROUNDS, independent, sampled_minima
from game import decision, paths
from panels import DATASETS, ROOT, load_data, prepare
from utility import Utility


def boosted_scorer(parts, groups):
    """Return a deterministic binary XGBoost oracle with local train/discovery cache."""
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    x, y, _ = parts["fit"]
    scores = {}

    def score(role, mask):
        if mask == 0:
            return 0.5
        indices = [c for i, g in enumerate(groups) if mask & (1 << i) for c in g]
        if (mask, role) not in scores:
            matrix = xgb.DMatrix(x[:, indices], label=y, nthread=1)
            clf = xgb.train(PARAMS, matrix, num_boost_round=ROUNDS)
            z, w, _ = parts[role]
            scores[mask, role] = float(
                roc_auc_score(w, clf.inplace_predict(z[:, indices]))
            )
        return scores[mask, role]

    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=DATASETS, default="madelon")
    parser.add_argument("--model", choices=["ridge", "tree", "xgb"], default="ridge")
    parser.add_argument(
        "--schedule", choices=["paths", "lazy", "independent"], default="paths"
    )
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=731000)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    task = {"abalone": "regression", "isolet": "multiclass"}.get(args.dataset, "binary")
    if args.model == "xgb" and task != "binary":
        parser.error("XGBoost timing protocol supports binary tasks only")
    if args.draws < 1 or not 0 < args.alpha <= 1:
        parser.error("draws must be positive, quota in (0,1]")
    start = time.perf_counter()
    parts, groups, features = prepare(
        args.dataset, *load_data(args.dataset), args.fold, 100
    )
    n = len(features)
    score = (
        boosted_scorer(parts, groups)
        if args.model == "xgb"
        else Utility(parts, groups, task, args.model).score
    )
    ready = time.perf_counter()
    edges = (paths if args.schedule == "paths" else independent)(
        n, args.draws, args.seed
    )
    report = sampled_minima(
        edges,
        lambda m: score("discovery", m),
        args.alpha,
        lazy=args.schedule == "lazy",
        complete=args.schedule == "paths",
    )
    elapsed = time.perf_counter() - ready
    raw = sum(1 << i for i, b in enumerate(report["labels"]) if b != -1)
    eps = 0.01 if task == "regression" else 0.005
    gate = decision("minpi", raw, n, eps, lambda m: score("gate", m))
    report.update(
        dataset=args.dataset,
        model=args.model,
        fold=args.fold,
        seed=args.seed,
        draws=args.draws,
        alpha=args.alpha,
        schedule=args.schedule,
        features=features,
        decision=gate,
        gate_margin=eps,
        screen_seconds=elapsed,
        total_seconds=time.perf_counter() - start,
        deleted=[v for i, v in enumerate(features) if not gate["kept"] & (1 << i)],
    )
    out = (
        args.out
        or ROOT
        / "analysis"
        / "quick"
        / f"{args.dataset}-{args.model}-{args.schedule}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "Screen",
        n,
        "features,",
        report["fits"],
        "nonempty discovery subsets,",
        round(elapsed, 3),
        "s. Proposed",
        gate["proposed"],
        "removed",
        gate["removed"],
    )
    print(out)


if __name__ == "__main__":
    main()
