"""Rebuild table summaries and seal decisions, valuations and audits."""

import argparse
import csv
from statistics import mean
import numpy as np
from scipy.stats import t
from cohort_study import digest, read, write
from dispatch_study import ROOT, OLD, PLAN_HASH

LOCK = ROOT / "evidence.json"
SIM = ROOT / "simulation"


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(row, **kwargs):
    for k, v in kwargs.items():
        if not abs(float(row[k]) - v) < 1e-12:
            raise ValueError((row, k, v))


def simulation():
    a = read(SIM / "audit.json")
    assert digest(SIM / "lock.json") == a["lock"] and a["plan"] == PLAN_HASH
    assert read(SIM / "lock.json")["records"] == digest(SIM / "validation.jsonl")
    for k, h in a["outputs"].items():
        assert digest(SIM / k) == h
    assert max(a["maximum_errors"].values()) < 1e-11
    raw = rows(SIM / "folds.csv")
    assert len(raw) == 7000
    vals = {}
    for row in rows(SIM / "summary.csv"):
        d, k, m = row["design"], row["metric"], row["method"]
        block = {
            int(r["seed"]): float(r[k])
            for r in raw
            if r["design"] == d and r["method"] == m
        }
        start = 812000 if d == "independent" else 813000
        assert set(block) == set(range(start, start + 500))
        x = vals[d, k, m] = np.array([block[i] for i in sorted(block)])
        check(row, mean=x.mean(), se=x.std(ddof=1) / np.sqrt(len(x)))
    for row in rows(SIM / "contrasts.csv"):
        d, k, m = row["design"], row["metric"], row["method"]
        x = vals[d, k, "p1"] - vals[d, k, m]
        se = x.std(ddof=1) / np.sqrt(len(x))
        q = t.ppf(0.975, len(x) - 1) * se
        check(row, delta=x.mean(), se=se, low=x.mean() - q, high=x.mean() + q)


def cost(by, i, k):
    return max(
        by[str((1 << i) + (1 << j))][k]
        - min(v[k] for mask, v in by.items() if int(mask) & (1 << j))
        for j in range(8)
        if i != j
    )


def real():
    audit = read(ROOT / "audit.json")
    assert audit["verified"] and audit["counts"]["linked_external"] == 50
    original = {tuple(list(r.values())[:4]): r for r in rows(OLD / "folds.csv")}
    matched = 0
    for pre, group, ref, n in [
        ("panel", "chosen", "segment", 11),
        ("backup", "backups", "p1", 7),
    ]:
        raw = rows(ROOT / (pre + "s.csv"))
        keys = list(raw[0])[4:]
        grouped = {}
        for lock, folder, result in [
            ("lock.json", "decisions", "outcomes"),
            ("reference_lock.json", "reference", "reference_outcomes"),
        ]:
            for name, h in read(ROOT / lock).items():
                p = read(ROOT / folder / name)
                ext = read(ROOT / result / name)
                assert (
                    digest(ROOT / folder / name) == ext["decision"] == h
                    and p["plan"] == PLAN_HASH
                )
                if folder == "decisions":
                    m = read(ROOT / "meta" / name)
                    e = read(ROOT / "test_meta" / name)
                    assert m["predictions_sha256"] == e["predictions_sha256"]
                    assert m["validation_sha256"] == p["validation"]
                for g, obj in ext["regimes"].items():
                    by = obj["by_mask"]
                    for method, items in p["regimes"][g][group].items():
                        key = (p["dataset"], str(p["fold"]), g, method)
                        if pre == "panel":
                            grouped[key] = {
                                k: mean(by[str(i)][k] for i in items) for k in keys
                            }
                            if key in original:
                                check(original[key], worst=grouped[key]["oracle"])
                                matched += 1
                        else:
                            grouped[key] = {
                                k: mean(cost(by, i, k) for i in items) for k in keys
                            }
        assert len(grouped) == len(raw) == 250 * n
        for row in raw:
            check(row, **grouped[tuple(list(row.values())[:4])])
        vals = {}
        for row in rows(ROOT / (pre + "_tasks.csv")):
            d, g, m = list(row.values())[:3]
            v = {k: mean(grouped[d, str(f), g, m][k] for f in range(5)) for k in keys}
            check(row, **v)
            vals[d, g, m] = v
        ds = sorted(set(i[0] for i in vals))
        assert len(ds) == 10
        rng = np.random.default_rng(819228)
        counts = np.array(
            [np.bincount(d, minlength=10) for d in rng.integers(0, 10, (50000, 10))]
        )
        for row in rows(ROOT / (pre + "_summary.csv")):
            g, k, m = list(row.values())[:3]
            x = np.array([vals[d, g, m][k] for d in ds])
            y = np.array([vals[d, g, ref][k] for d in ds]) - x
            samples = (counts * y).sum(axis=1) / 10
            lower, a, b, u = np.percentile(samples, [1.25, 2.5, 97.5, 98.75])
            check(
                row,
                mean=x.mean(),
                median=np.median(x),
                diff=y.mean(),
                se=samples.std(ddof=1),
                lo95=a,
                hi95=b,
                lo975=lower,
                hi975=u,
                wins=sum(y < -1e-12),
                ties=sum(abs(y) <= 1e-12),
                losses=sum(y > 1e-12),
            )
    assert matched == 1350


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if not __debug__ or digest(ROOT / "PLAN.md") != PLAN_HASH:
        raise RuntimeError("protocol or execution flags changed")
    real()
    simulation()
    records = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in ROOT.rglob("*")
        if p.is_file() and p != LOCK and p.name != "README.md"
    }
    if args.create:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        write(LOCK, records)
    old = read(LOCK)
    if records != old:
        raise ValueError(
            [k for k in set(old) | set(records) if old.get(k) != records.get(k)]
        )
    print("Checked all estimates. Verified", len(records), "files.", digest(LOCK))
