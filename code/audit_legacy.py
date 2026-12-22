"""Recompute diagnostics from the six published legacy datasets. No model fits."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("abalone", "credit_card_fraud", "gisette", "isolet", "madelon", "spambase")
SPLITS = {
    s: ROOT / "results" / "icomp2026_formal" / f"icomp2026-formal-v1-s{batch}"
    for batch in ("42-123", "456-789", "1024")
    for s in map(int, batch.split("-"))
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlap(dataset, target):
    """Count rows with an identical predictor vector in a different partition."""
    path = ROOT / "data" / "raw" / f"{dataset}.csv"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = pd.read_csv(path, float_precision="round_trip")
    y = frame.pop(target).to_numpy()
    x = frame.to_numpy(dtype=float)
    assert np.isfinite(x).all()
    _, groups = np.unique(x, axis=0, return_inverse=True)
    rows = []
    for seed, folder in SPLITS.items():
        with (folder / "data_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            record, = (r for r in csv.DictReader(f)
                       if r["dataset_id"] == dataset and int(r["seed"]) == seed)
        assert record["raw_file_sha256"] == digest and record["target"] == target
        meta = read(folder / "preprocess" / dataset / f"s{seed}" / "split_metadata.json")
        train, val, test = (np.array(meta[f"{key}_indices"]) for key in ("train", "val", "test"))
        assert np.array_equal(np.sort(np.r_[train, val, test]), np.arange(len(x)))
        seen = np.isin(groups[test], groups[np.r_[train, val]])
        rows.append(dict(seed=seed, test_rows=len(test), test_positive=int(y[test].sum()),
                         test_seen_in_train=int(np.isin(groups[test], groups[train]).sum()),
                         test_seen_in_train_or_val=int(seen.sum()),
                         test_positive_seen_in_train_or_val=int(y[test][seen].sum()),
                         val_rows=len(val), val_seen_in_train=int(np.isin(groups[val], groups[train]).sum())))
    return rows


def replay(plan, method):
    """Replay the archived min_shap.py and banzhaf_fs.py RNG, including stopping."""
    features = plan["features"]
    counts = dict.fromkeys(features, 0)
    rng = np.random.default_rng(plan["seed"])
    seen = {frozenset(features)}
    calls = 1
    for index in range(plan["budget"]):
        size = int(rng.integers(0, max(1, len(features) // 3) + 1))
        base = frozenset(rng.choice(features, size=size, replace=False).tolist())
        seen.add(base)
        calls += 1
        outside = [f for f in features if f not in base]
        rng.shuffle(outside)
        for feature in outside[:5]:
            counts[feature] += 1
            calls += 1
            seen.add(base | {feature})
        if method == "minshap_bottom":
            if min(counts.values()) >= 1 and index >= 50:
                break
        elif min(counts.values()) >= 2 and index >= 20:
            break
    saved = next(m for m in plan["methods"] if m["method"] == method)
    assert len(seen) == saved["coalition_count"]
    scores = next(m["values"] for m in plan["scores"] if m["method"] == method)
    assert all(r["score"] == 0 for r in scores if not counts[r["feature"]])
    return dict(calls=calls, unique_masks=len(seen), marginal_draws=sum(counts.values()),
                unmeasured=sum(v == 0 for v in counts.values()))


def unit(dataset, seed, folder):
    suffix = Path(dataset) / f"s{seed}"
    path = folder / "removal" / suffix
    plan = read(path / "selection_plan.json")
    removal = read(path / "minppi" / "results.json")
    gate = plan["safety_gate"]
    assert plan["k"] == removal["k"] == (plan["raw_k"] if gate["accepted"] else 0)
    delta = removal["rows"][0]["delta_utility"]
    margin = gate["noninferiority_margin"]
    budget = plan["budget"]
    est = read(folder / "estimator" / suffix / "hybrid" / f"b{budget}" / "scores.json")
    assert est["logical_unique_coalition_count"] == removal["selection_coalition_count"]
    full, filtered = (read(folder / "nsga2" / suffix / arm / "results.json")
                      for arm in ("full", "minppi_prefilter"))
    assert full["ref_point"] == filtered["ref_point"]
    assert full["original_dimension"] == filtered["original_dimension"] == len(plan["features"])
    result = dict(dataset=dataset, seed=seed, n=len(plan["features"]), budget=budget,
                  raw_k=plan["raw_k"], k=plan["k"], gate_pass=gate["accepted"],
                  margin=margin, delta_test=delta, breach=delta < -margin,
                  delta_test_hv=filtered["test_hv"] - full["test_hv"],
                  minpi=dict(calls=est["logical_evaluation_count"],
                             unique_masks=est["logical_unique_coalition_count"]),
                  minshap=replay(plan, "minshap_bottom"), banzhaf=replay(plan, "banzhaf_bottom"))
    if seed == 42:
        grid = read(folder / "alpha" / suffix / "selection_plan.json")["entries"]
        point, = (p for p in grid if p["alpha"] == plan["alpha"])
        assert set(point["removed_features"]) == set(gate["raw_harmful_features"])
        result["sweep_k_at_0.95"] = point["harmful_count"]
        result["sweep_differs_from_gated"] = point["harmful_count"] != plan["k"]
    return result


def main():
    rows = [unit(d, s, folder) for d in DATASETS for s, folder in SPLITS.items()]
    hv = {d: fmean(r["delta_test_hv"] for r in rows if r["dataset"] == d) for d in DATASETS}
    audit = {
        "scope": "Archived six-dataset analysis only. Descriptive diagnostics on repeated splits.",
        "counts": "Calls include repeats. Unique masks are within-method distinct coalitions. "
                  "Neither counts physical fits. MinPI uses the maximum-budget hybrid checkpoint. "
                  "Baseline calls and unmeasured features use RNG replay checked against saved mask counts.",
        "overlap": "Exact raw numeric X equality excluding y. Counts are rows, not distinct vectors. "
                   "Matching X does not prove identical individuals or identify the direction of bias.",
        "raw_x_overlap": {d: overlap(d, t) for d, t in
                          (("spambase", "is_spam"), ("credit_card_fraud", "Class"))},
        "gate": dict(units=len(rows), no_candidates=sum(not r["raw_k"] for r in rows),
                     vetoed=sum(not r["gate_pass"] for r in rows),
                     active=sum(r["k"] > 0 for r in rows),
                     active_breaches=sum(r["breach"] and r["k"] > 0 for r in rows)),
        "test_hv": dict(direction="MinPI prefilter minus full NSGA-II, paired within dataset and seed",
                        by_dataset=hv, macro=fmean(hv.values()),
                        leave_out={d: fmean(v for k, v in hv.items() if k != d) for d in DATASETS}),
        "units": rows,
    }
    out = ROOT / "analysis" / "legacy_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out, audit["gate"], audit["test_hv"])


if __name__ == "__main__":
    main()
