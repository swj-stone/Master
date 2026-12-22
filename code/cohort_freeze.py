"""Preserve the local evidence used in the paper and verify a score replay."""

from argparse import ArgumentParser
import csv
from statistics import mean, median

import numpy as np

from cohort_study import ROOT, METHODS, REGIMES, read, digest, write

LOCK = ROOT / "evidence.json"


def data(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    a = read(ROOT / "audit.json")
    assert a["verified"] and a["counts"]["test_risks"] == 4200
    assert read(ROOT / "mechanism" / "audit.json")["max_risk_error"] < 1e-12
    rows = data("folds.csv")
    results = {(r["regime"], r["method"]): r for r in data("summary.csv")}
    datasets = sorted({r["dataset"] for r in rows})
    assert len(datasets) == 10
    draws = np.random.default_rng(741927).integers(0, 10, (50000, 10))
    counts = np.array([(draws == i).sum(axis=1) for i in range(10)]).T
    for g in REGIMES:
        for metric in ("worst", "hv", "t0", "t25", "t50", "t75", "t100", "validation"):
            vals = {}
            for m in METHODS:
                group = [r for r in rows if r["method"] == m and r["regime"] == g]
                assert len(group) == 50
                vals[m] = np.array(
                    [
                        mean(float(r[metric]) for r in group if r["dataset"] == d)
                        for d in datasets
                    ]
                )
                key = "mean" if metric == "worst" else metric
                assert abs(float(results[g, m][key]) - mean(vals[m])) < 1e-12
            if metric != "worst":
                continue
            for m in METHODS:
                row = results[g, m]
                diff = vals["segment"] - vals[m]
                sample = counts @ diff / 10
                low, high = np.percentile(sample, [2.5, 97.5])
                check = dict(
                    diff=mean(diff),
                    median=median(vals[m]),
                    lo=low,
                    hi=high,
                    paired_se=sample.std(ddof=1),
                    wins=(diff < -1e-12).sum(),
                    losses=(diff > 1e-12).sum(),
                    ties=(abs(diff) <= 1e-12).sum(),
                )
                assert all(abs(float(row[k]) - v) < 1e-12 for k, v in check.items())
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and path != LOCK
            and (path.suffix in (".json", ".csv", ".sha256") or path.name == "PLAN.md")
        ):
            files[path.relative_to(ROOT).as_posix()] = digest(path)
    return files


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    files = verify()
    if args.create:
        if LOCK.exists():
            raise FileExistsError("evidence lock already exists")
        write(LOCK, files)
    original = read(LOCK)
    for k, h in original.items():
        if files.get(k) != h:
            raise ValueError(f"changed evidence: {k}")
    assert set(original) == set(files)
    print("Verified", len(files), "files", digest(LOCK))
