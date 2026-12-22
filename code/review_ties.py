"""Replay backup nominations with validation-only tie resolution, then score."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from scipy.stats import t

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
SRC, DEST = ANALYSIS / "dispatch", ANALYSIS / "review" / "ties"
MANIFEST = "b2b668ad020590091ce8bce9271f94f381dab29e05ec4b79edd281f52eacb427"
PLAN = "994c5a3f1e04e780522358469a236c346136dc32bc29b354e62cf1b100ce2788"
GROUPS = range(8)
MASKS = [d for d in range(256) if d.bit_count() == 2]
EPS = 1e-12
ORIGINAL = ("p0", "p1", "mean", "banzhaf", "center", "single", "uniform")
METHODS = ORIGINAL + ("p0_p1", "p0_banzhaf", "p0_mean")
CONTRASTS = [
    ("p1", "p0"),
    ("p0_banzhaf", "p0"),
    ("p0_p1", "p0"),
    ("p0_p1", "p0_banzhaf"),
    ("p1", "p0_p1"),
    ("p1", "mean"),
    ("p0_p1", "p0_mean"),
    ("p1", "p0_banzhaf"),
    ("p1", "banzhaf"),
    ("p1", "center"),
]
METRICS = ("opportunity", "policy", "fixed")
SIM = ("independent", "correlated")
REAL = ("pc", "random")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def save(name, data):
    with (DEST / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def verify_plan():
    check(digest(DEST / "PLAN.md") == PLAN, "Study plan changed")
    check(digest(SRC / "evidence.json") == MANIFEST, "Dispatch manifest changed")
    return json.loads((SRC / "evidence.json").read_bytes())


def argmin(values, allowed=GROUPS):
    limit = min(values[i] for i in allowed) + EPS
    return [i for i in allowed if values[i] <= limit]


def profile(risks):
    """Rows index the first withdrawal. Columns index the nominated backup."""
    check(sorted(risks) == MASKS, "Need every two-group deletion")
    loss = np.full((8, 8), np.inf)
    for mask, value in risks.items():
        i, j = [i for i in GROUPS if mask & (1 << i)]
        loss[i, j] = loss[j, i] = value
    minima = loss.min(axis=1)
    extra = loss - minima[:, None]
    np.fill_diagonal(extra, 0)
    return dict(
        p0=minima - minima.min(), p1=extra.max(axis=0), mean=extra.sum(axis=0) / 7
    )


def nominate(scores):
    winners = {k: argmin(v) for k, v in scores.items()}
    for key in ("banzhaf", "p1", "mean"):
        winners["p0_" + key] = argmin(scores[key], winners["p0"])
    return winners


def validate(g, task, fold, a, b, risks, archived):
    mid = (np.asarray(a) + np.asarray(b)) / 2
    check(mid.shape == (256,) and np.all((mid >= 0) & (mid <= 1)), "Utilities")
    signs = np.where(np.arange(256)[:, None] & (1 << np.arange(8)), 1, -1)
    choices = nominate(dict(**profile(risks), banzhaf=mid @ signs / 128))
    check(set(archived) == set(ORIGINAL), "Missing archival methods")
    for key in choices.keys() & archived.keys():
        check(choices[key] == archived[key], (g, task, fold, key))
    # Center, single risk and uniform are unchanged from dispatch.
    choices.update(archived)
    return dict(design=g, task=task, fold=fold, choices=choices)


def nominations():
    """Read only validation evidence and the old validation decisions."""
    manifest = verify_plan()

    def source(name):
        path = SRC / name
        check(digest(path) == manifest[name], name)
        return path

    records = []
    with source("simulation/validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records.append(
                validate(
                    row["design"],
                    str(row["seed"]),
                    0,
                    row["a"],
                    row["b"],
                    dict(zip(MASKS, row["risks"], strict=True)),
                    row["nominees"],
                )
            )
    for k, g in enumerate(SIM):
        actual = sorted(int(r["task"]) for r in records if r["design"] == g)
        start = 812000 + 1000 * k
        check(actual == list(range(start, start + 500)), g)
    files = json.loads(source("lock.json").read_bytes())
    for name, expected in sorted(files.items()):
        path = source("decisions/" + name)
        check(digest(path) == expected, name)
        orig = json.loads(path.read_bytes())
        val_path = source("validation/" + name)
        check(digest(val_path) == orig["validation"], name)
        val = json.loads(val_path.read_bytes())
        for g in REAL:
            data = val["regimes"][g]
            action = orig["regimes"][g]
            risks = {int(m): r for m, r in action["risks"].items()}
            records.append(
                validate(
                    g,
                    orig["dataset"],
                    orig["fold"],
                    data["first"],
                    data["second"],
                    risks,
                    action["backups"],
                )
            )
    check(len(records) == 1100, "Panel count")
    return (
        json.dumps(
            dict(plan=PLAN, manifest=MANIFEST, nominations=records),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def lock():
    content = nominations()
    path = DEST / "lock.json"
    if path.exists():
        check(content == path.read_bytes(), "Refusing to overwrite locked choices")
    else:
        path.write_bytes(content)
    print("Locked 1,100 sets of validation nominations", digest(path))


def evaluation_tables(manifest):
    for name in (
        "simulation/risks.csv",
        "simulation/folds.csv",
        "backups.csv",
        "simulation/contrasts.csv",
        "backup_summary.csv",
    ):
        check(digest(SRC / name) == manifest[name], name)
    tables, legacy = defaultdict(dict), {}
    for r in rows(SRC / "simulation/risks.csv"):
        key = r["design"], r["seed"], 0
        tables[key][int(r["mask"])] = {m: float(r[m]) for m in METRICS}
    for r in rows(SRC / "simulation/folds.csv"):
        key = r["design"], r["seed"], 0
        legacy[key, r["method"]] = [float(r[m]) for m in METRICS]
    for name in sorted(json.loads((SRC / "lock.json").read_bytes())):
        path = SRC / "outcomes" / name
        check(digest(path) == manifest["outcomes/" + name], name)
        record = json.loads(path.read_bytes())
        for g in REAL:
            key = g, record["dataset"], record["fold"]
            for mask, entry in record["regimes"][g]["by_mask"].items():
                tables[key][int(mask)] = dict(
                    opportunity=entry["oracle"],
                    policy=entry["policy"],
                    fixed=entry["fixed"],
                )
    for r in rows(SRC / "backups.csv"):
        if r["regime"] in REAL:
            key = r["regime"], r["dataset"], int(r["fold"])
            legacy[key, r["method"]] = [
                float(r[m]) for m in ("oracle", "policy", "fixed")
            ]
    check(len(tables) == 1100 and len(legacy) == 7700, "Archived outcomes")
    return tables, legacy


def outside(choices):
    mass = len(set(choices["p1"]) - set(choices["p0"])) / len(choices["p1"])
    return dict(
        initial_size=len(choices["p0"]),
        p1_size=len(choices["p1"]),
        outside_probability=mass,
        any_outside=int(mass > 0),
        only_outside=int(mass == 1),
    )


def evaluate(records, manifest):
    tables, legacy = evaluation_tables(manifest)
    results, events, errors = [], [], []
    for r in records:
        g, task, fold, choices = (r[k] for k in ("design", "task", "fold", "choices"))
        key = g, task, fold
        meta = dict(design=g, task=task, fold=fold)
        events.append(dict(**meta, **outside(choices)))
        for idx, metric in enumerate(METRICS):
            external = profile({m: v[metric] for m, v in tables[key].items()})["p1"]
            x = {k: fmean(external[i] for i in choices[k]) for k in METHODS}
            for k in ORIGINAL:
                errors.append(abs(x[k] - legacy[key, k][idx]))
            check(
                abs(
                    (x["p1"] - x["p0"])
                    - ((x["p1"] - x["p0_p1"]) + (x["p0_p1"] - x["p0"]))
                )
                <= EPS,
                "Path decomposition",
            )
            results.append(dict(**meta, metric=metric, **x))
    check(max(errors) <= EPS, "Original backup outcomes changed")
    return results, events, max(errors)


def contrast(x, samples=None):
    if samples is None:
        se = stdev(x) / sqrt(len(x))
        radius = t.ppf(0.975, len(x) - 1) * se
        low, high = fmean(x) - radius, fmean(x) + radius
    else:
        boot = x[samples].mean(axis=1)
        se = boot.std(ddof=1)
        low, high = np.quantile(boot, [0.025, 0.975])
    return dict(
        delta=fmean(x),
        se=se,
        low=low,
        high=high,
        wins=int((x < -EPS).sum()),
        ties=int((abs(x) <= EPS).sum()),
        losses=int((x > EPS).sum()),
    )


def summarize(results, events):
    task_means, means, paired, rates = [], [], [], []
    draws = np.random.default_rng(819228).integers(0, 10, (50000, 10))
    for g in SIM + REAL:
        e = [row for row in events if row["design"] == g]
        rates.append(
            dict(
                design=g,
                panels=len(e),
                initial_two=sum(r["initial_size"] == 2 for r in e),
                mean_initial_size=fmean(r["initial_size"] for r in e),
                p1_unique=sum(r["p1_size"] == 1 for r in e),
                any_outside=sum(r["any_outside"] for r in e),
                only_outside=sum(r["only_outside"] for r in e),
                outside_probability=fmean(r["outside_probability"] for r in e),
            )
        )
        for metric in METRICS:
            grouped = defaultdict(list)
            for row in results:
                if (row["design"], row["metric"]) == (g, metric):
                    grouped[row["task"]].append(row)
            check(len(grouped) == (500 if g in SIM else 10), "Grouping")
            averaged = []
            for task, entries in sorted(grouped.items()):
                check(
                    sorted(r["fold"] for r in entries)
                    == ([0] if g in SIM else list(range(5))),
                    task,
                )
                values = {k: fmean(r[k] for r in entries) for k in METHODS}
                if g in REAL:
                    task_means.append(
                        dict(design=g, task=task, metric=metric, **values)
                    )
                averaged.append(values)
            x = {k: np.array([r[k] for r in averaged]) for k in METHODS}
            meta = dict(design=g, metric=metric, units=len(averaged))
            means.append(dict(**meta, **{k: fmean(v) for k, v in x.items()}))
            for left, right in CONTRASTS:
                stats = contrast(x[left] - x[right], draws if g in REAL else None)
                paired.append(dict(**meta, left=left, right=right, **stats))
    return task_means, means, paired, rates


def verify_contrasts(paired):
    historical = {}
    for r in rows(SRC / "simulation/contrasts.csv"):
        historical[r["design"], r["metric"], r["method"]] = [
            float(r[k])
            for k in ("delta", "se", "low", "high", "wins", "ties", "losses")
        ]
    for r in rows(SRC / "backup_summary.csv"):
        m = "opportunity" if r["metric"] == "oracle" else r["metric"]
        historical[r["regime"], m, r["method"]] = [
            float(r[k])
            for k in ("diff", "se", "lo95", "hi95", "wins", "ties", "losses")
        ]
    errors = []
    for r in paired:
        if r["left"] == "p1" and r["right"] in ORIGINAL:
            new = [
                r[k] for k in ("delta", "se", "low", "high", "wins", "ties", "losses")
            ]
            ref = historical[r["design"], r["metric"], r["right"]]
            errors.append(float(np.max(np.abs(np.array(new) - ref))))
    check(len(errors) == 48 and max(errors) <= EPS, "Original contrasts changed")
    return max(errors)


def report():
    locked = (DEST / "lock.json").read_bytes()
    check(nominations() == locked, "Nomination replay")
    results, events, error = evaluate(json.loads(locked)["nominations"], verify_plan())
    tasks, means, paired, rates = summarize(results, events)
    delta = verify_contrasts(paired)
    files = {
        "folds.csv": results,
        "events.csv": events,
        "tasks.csv": tasks,
        "means.csv": means,
        "contrasts.csv": paired,
        "outside.csv": rates,
    }
    for name, data in files.items():
        save(name, data)
    audit = dict(
        plan=PLAN,
        evidence=MANIFEST,
        lock=digest(DEST / "lock.json"),
        original_costs_checked=len(results) * len(ORIGINAL),
        max_cost_error=error,
        original_contrasts_checked=48,
        max_contrast_error=delta,
        outputs={name: digest(DEST / name) for name in files},
    )
    (DEST / "audit.json").write_bytes((json.dumps(audit, indent=2) + "\n").encode())
    print("Verified", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "report"])
    (lock if parser.parse_args().stage == "lock" else report)()
