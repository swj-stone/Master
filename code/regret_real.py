"""Rebuild the paired discovery and gate tables, without loading any outcomes."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from run_index import DATASETS, N, OUT, Utility, load_data, panel, task_of

ANALYSIS = OUT.parent
DEST = ANALYSIS / "regret"
SIZE = 1 << N
TOL = 1e-12


def check(values, old):
    err = max((abs(values[int(m)] - v) for m, v in old.items()), default=0.0)
    if not err <= TOL:
        raise ValueError(f"old score mismatch: {err}")
    return err


def replay(name):
    data = load_data(name)
    folds_sha256 = sha256(data[2].astype("uint8").tobytes()).hexdigest()
    task = task_of(name)
    checks = []
    for fold in range(5):
        raw = (OUT / name / str(fold) / "plan.json").read_bytes()
        plan = json.loads(raw)
        parts, groups, labels = panel(name, data, fold)
        if (
            (plan["dataset"], plan["fold"], plan["labels"], plan["groups"])
            != (name, fold, labels, groups)
            or len(groups) != N
            or plan["folds_sha256"] != folds_sha256
            or set(plan["scores"]) != {str(m) for m in range(SIZE)}
        ):
            raise ValueError(f"index panel mismatch for {name} fold {fold}")

        model = Utility(
            {k: parts[k] for k in ("fit", "discovery", "gate")}, groups, task, "ridge"
        )
        first = [model.score("discovery", m) for m in range(SIZE)]
        second = [model.score("gate", m) for m in range(SIZE)]
        discovery_error = check(first, plan["scores"])
        gate_error = 0.0
        overlap, sources = set(), {}
        # Include all earlier same-panel gate queries, even from abalone search.
        for directory, track in (
            ("runs", f"exact-{fold}"),
            ("runs", f"search-{fold}"),
            ("protection", f"exact-{fold}"),
            ("comparison", str(fold)),
        ):
            path = ANALYSIS / directory / name / track / "plan.json"
            if not path.is_file():
                continue
            old = json.loads(path.read_bytes())
            if old["labels"] != labels and not track.startswith("exact-"):
                continue
            if (
                (old["dataset"], old["fold"], old["labels"], old.get("groups", groups))
                != (name, fold, labels, groups)
                or old["folds_sha256"] != folds_sha256
                or old.get("learner", "ridge") != "ridge"
            ):
                raise ValueError(f"gate panel mismatch in {path}")
            log = old.get("log", old)
            if "discovery" in log:
                discovery_error = max(discovery_error, check(first, log["discovery"]))
            gate_error = max(gate_error, check(second, log["gate"]))
            overlap.update(log["gate"])
            sources[f"{directory}/{track}"] = len(log["gate"])
        record = dict(
            dataset=name, fold=fold, n=N, labels=labels, task=task,
            first=first, second=second, folds_sha256=folds_sha256,
            plan_sha256=sha256(raw).hexdigest(),
        )
        text = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        path = DEST / "real" / f"{name}-{fold}.json"
        path.write_text(text, encoding="utf-8")
        checks.append(dict(
            dataset=name, fold=fold, max_discovery_error=discovery_error,
            max_gate_error=gate_error, distinct_gate_checks=len(overlap),
            gate_sources=sources, sha256=sha256(path.read_bytes()).hexdigest(),
        ))
    return checks


def main():
    (DEST / "real").mkdir(parents=True, exist_ok=True)
    folds = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for checks in pool.map(replay, DATASETS):
            folds.extend(checks)
            print("verified", checks[0]["dataset"], flush=True)
    if len(folds) != 50:
        raise ValueError("incomplete replay")
    summary = dict(
        first="discovery", second="gate", learner="ridge", tolerance=TOL,
        mask_order="0 through 255 inclusive, raw utility",
        discovery_scores=len(folds) * SIZE, gate_scores=len(folds) * SIZE,
        discovery_checks=len(folds) * SIZE,
        distinct_gate_checks=sum(r["distinct_gate_checks"] for r in folds),
        folds_with_gate_reference=sum(r["distinct_gate_checks"] > 0 for r in folds),
        max_discovery_error=max(r["max_discovery_error"] for r in folds),
        max_gate_error=max(r["max_gate_error"] for r in folds),
    )
    print(summary)
    (DEST / "real_checks.json").write_text(
        json.dumps(dict(**summary, folds=folds), allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
