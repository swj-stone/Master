"""Exploratory, exhaustive eight-group diagnostic on the frozen .95 games.

For each discovery game P is the union of one deterministic representative
per nondominated point. Every panel containing P preserves the discovery
envelope exactly. This says nothing about generalization to new rows.
"""

# ruff: noqa: E402
import os

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import reduce
from hashlib import sha256
import json
from operator import or_
from statistics import fmean

from fronts import front, hv
from game import decision
from panels import DATASETS, ROOT, load_data, prepare
from utility import Utility


SOURCE = ROOT / "analysis" / "runs"
OUT = ROOT / "analysis" / "protection"
TRACKS = {"exact": "ridge", "tree": "tree"}
METHODS = ("minpi", "protect", "union_only")
ALPHA = 0.95


def save(path, obj):
    payload = (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode()
    stage = path.with_suffix(".partial")
    stage.write_bytes(payload)
    stage.replace(path)
    return sha256(payload).hexdigest()


def freeze(scores, n, epsilon, gate):
    """Derive all decisions with discovery and gate utilities only."""
    full = (1 << n) - 1
    if scores.keys() != set(range(full + 1)) or scores[full] <= 0:
        raise ValueError("need a complete positive-reference game")
    quota = ALPHA * scores[full]
    raw = full
    for i in range(n):
        bit = 1 << i
        if any(u >= quota > scores[s | bit] for s, u in scores.items() if not s & bit):
            raw ^= bit
    archive = front(scores, n)
    union = reduce(or_, archive, 0)
    area = hv(scores, n)

    def loss(mask):
        return area - hv({m: u for m, u in scores.items() if m & ~mask == 0}, n)

    decisions = {}
    for method, panel in zip(METHODS, (raw, raw | union, union), strict=True):
        d = decision(method, panel, n, epsilon, gate)
        d.update(raw_loss=loss(panel), loss=loss(d["kept"]))
        if method != "minpi" and (d["raw_loss"] != 0 or d["loss"] != 0):
            raise ArithmeticError(
                "retaining the discovery front must preserve its area"
            )
        decisions[method] = d
    return dict(
        alpha=ALPHA,
        quota=quota,
        front=archive,
        union=union,
        full_hv=area,
        decisions=decisions,
    )


def score_frozen(plan, test):
    base = test((1 << plan["n"]) - 1)
    policies = {}
    for method, d in plan["decisions"].items():
        delta = test(d["kept"]) - base
        policies[method] = dict(**d, delta=delta, breach=delta < -plan["epsilon"])
    return dict(full_test=base, policies=policies)


def rotation(name, f, track, assignment, parts, groups, labels):
    path = SOURCE / name / f"{track}-{f}"
    payload = (path / "plan.json").read_bytes()
    digest = sha256(payload).hexdigest()
    p = json.loads(payload)
    if (
        (path / "folds.bin").read_bytes() != assignment
        or p["folds_sha256"] != sha256(assignment).hexdigest()
        or (
            p["dataset"],
            p["fold"],
            p["mode"],
            p["learner"],
            p["n"],
            p["groups"],
            p["labels"],
        )
        != (name, f, track, TRACKS[track], 8, groups, labels)
    ):
        raise ValueError(f"source panel mismatch in {path}")
    model = Utility(parts, groups, p["task"], p["learner"])
    gate = {}

    def query(mask):
        value = model.score("gate", mask)
        gate[mask] = value
        if value != p["log"]["gate"].get(str(mask), value):
            raise ValueError(f"gate utility mismatch in {path}")
        return value

    scores = {int(m): u for m, u in p["scores"].items()}
    trial = freeze(scores, 8, p["epsilon"], query)
    (rec,) = (r for r in p["records"] if r["game"]["alpha"] == ALPHA)
    (original,) = (d for d in rec["decisions"] if d["method"] == "minpi")
    if original != trial["decisions"]["minpi"] or trial["full_hv"] != p["full_hv"]:
        raise ValueError(f"original decision mismatch in {path}")

    metadata = dict(
        dataset=name,
        fold=f,
        track=track,
        learner=p["learner"],
        n=8,
        epsilon=p["epsilon"],
        labels=labels,
        source_plan_sha256=digest,
        folds_sha256=p["folds_sha256"],
    )
    plan = dict(**metadata, **trial, gate=gate)
    folder = OUT / name / path.name
    folder.mkdir(parents=True, exist_ok=True)
    frozen = save(folder / "plan.json", plan)
    result = score_frozen(plan, lambda m: model.score("test", m))
    archive = (path / "outcomes.json").read_bytes()
    source = json.loads(archive)
    (record,) = (r for r in source["records"] if r["alpha"] == ALPHA)
    (reference,) = (d for d in record["policies"] if d["method"] == "minpi")
    if (
        source["plan_sha256"] != digest
        or source["full_test"] != result["full_test"]
        or reference != result["policies"]["minpi"]
    ):
        raise ValueError(f"original test result mismatch in {path}")
    save(
        folder / "outcomes.json",
        dict(
            **result,
            plan_sha256=frozen,
            source_outcomes_sha256=sha256(archive).hexdigest(),
        ),
    )
    rows = []
    for d in result["policies"].values():
        rows.append(
            dict(
                dataset=name,
                fold=f,
                track=track,
                learner=p["learner"],
                **d,
                union=trial["union"],
                compression=d["removed"] / 8,
                active=int(d["removed"] > 0),
                veto=int(d["proposed"] > 0 and d["removed"] == 0),
                lost=int(d["loss"] > 1e-12),
                raw_changed=int(d["raw"] != original["raw"]),
                kept_changed=int(d["kept"] != original["kept"]),
                utility_change_vs_minpi=d["delta"] - reference["delta"],
            )
        )
    return rows


def run_dataset(name):
    data = load_data(name)
    assignment = data[-1].astype("uint8").tobytes()
    rows = []
    for f in range(5):
        parts, groups, labels = prepare(name, *data, f, 8)
        for track in TRACKS:
            rows.extend(rotation(name, f, track, assignment, parts, groups, labels))
    print(name, "complete", flush=True)
    return rows


def summarize(rows):
    counts = (
        "active",
        "breach",
        "lost",
        "veto",
        "proposed",
        "removed",
        "raw_changed",
        "kept_changed",
    )
    return dict(
        rotations=len(rows),
        **{k: sum(r[k] for r in rows) for k in counts},
        compression=fmean(r["compression"] for r in rows),
        mean_loss=fmean(r["loss"] for r in rows),
        mean_test_change={
            name: fmean(r["delta"] for r in rows if r["dataset"] == name)
            for name in DATASETS
        },
    )


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for ds in pool.map(run_dataset, DATASETS) for r in ds]
    if len(rows) != 180:
        raise RuntimeError("incomplete diagnostic")
    with (OUT / "folds.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for track in TRACKS:
        report[track] = {}
        for method in METHODS:
            subset = [r for r in rows if r["track"] == track and r["method"] == method]
            report[track][method] = summarize(subset)
    save(OUT / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
