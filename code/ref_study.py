"""Lock choices before scoring nominations against two opportunity sets."""

import argparse
import csv
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import fmean

import dispatch_sim as ds  # configure numerical threads before NumPy
import nom_sweep as sw
import numpy as np
import ref_risk as rr
from review_ties import argmin, profile

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "analysis"
OUT = ROOT / "reference" / "study"
PLAN = "a846441f87f999a7aa25554944d35f2d92e4845be1b3e2beda308edb098d2792"
PRIOR = "d5f51ff88bd7e29e7afee6bbe586c1e58817160db278bc0a5e0ced5b4f17cdc4"
FIELDS = dict(g_all="p1", g_mean="mean", initial="p0", g_tie="p0_p1", center="center")
EXTRA = dict(
    g_all="unrestricted",
    g_mean="mean",
    initial="initial",
    g_tie="restricted",
    center="center",
)
METRICS = {"policy": "L", "opportunity": "Rv"}


def verified(path, key):
    raw = path.read_bytes()
    ds.require(sha256(raw).hexdigest() == key, path)
    return raw


def sources():
    """Address previous inputs by their original evidence hashes."""
    verified(OUT.parent / "PLAN.md", PLAN)
    manifest = json.loads(verified(ROOT / "nomination/evidence.json", PRIOR))
    for sub in ("dispatch", "review"):
        keys = json.loads(
            verified(
                ROOT / sub / "evidence.json", manifest[f"analysis/{sub}/evidence.json"]
            )
        )
        if sub == "dispatch":
            keys = {"analysis/dispatch/" + k: v for k, v in keys.items()}
        manifest.update(keys)

    def content(name):
        return verified(ROOT / name, manifest["analysis/" + name])

    return content


def metadata(study, split, task=None, fold=None, rho=None, seed=None):
    return dict(study=study, split=split, task=task, fold=fold, rho=rho, seed=seed)


def table(pair):
    return pair["first"], pair["second"]


def task_job(key, validation, action, test, nominees, names):
    scores = table(validation)
    menus = {int(k): v for k, v in action["menus"].items()}
    choices = {k: nominees[v] for k, v in names.items()}
    return key, choices, sw.fingerprint(menus), sw.fingerprint(scores), scores, test


def tasks(content, external):
    """Read test tables only in the evaluation phase after checking the lock."""
    old = json.loads(content("review/ties/lock.json"))
    prior = {
        (r["task"], r["fold"], r["design"]): r["choices"] for r in old["nominations"]
    }
    decisions = json.loads(content("dispatch/lock.json"))
    for name, key in sorted(decisions.items()):
        raw = content("dispatch/decisions/" + name)
        ds.require(sha256(raw).hexdigest() == key, name)
        action = json.loads(raw)
        va = content("dispatch/validation/" + name)
        ds.require(sha256(va).hexdigest() == action["validation"], name)
        val = json.loads(va)
        test = json.loads(content("dispatch/external/" + name)) if external else None
        task, fold = action["dataset"], action["fold"]
        for row in [val, test] if external else [val]:
            ds.require((row["dataset"], row["fold"]) == (task, fold), name)
        for g in ("pc", "random"):
            yield task_job(
                metadata("original", g, task, fold),
                val["regimes"][g],
                action["regimes"][g],
                table(test["regimes"][g]) if external else None,
                prior[task, fold, g],
                FIELDS,
            )
    v = content("nomination/tasks/validation.json")
    raw = content("nomination/tasks/lock.json")
    lock = json.loads(raw)
    ds.require(lock["validation"] == sha256(v).hexdigest(), "additional validation")
    test = json.loads(content("nomination/tasks/external.json")) if external else None
    if external:
        ds.require(test["lock"] == sha256(raw).hexdigest(), "additional lock")
    for j, (val, acts) in enumerate(zip(json.loads(v), lock["choices"], strict=True)):
        task, fold = val["task"], val["fold"]
        if external:
            te = test["tests"][j]
            ds.require(
                (te["task"], te["fold"]) == (task, fold), "additional task order"
            )
        for g in ("pc", "random"):
            yield task_job(
                metadata("extra", g, task, fold),
                val["scores"][g],
                acts[g]["plan"],
                table(te["scores"][g]) if external else None,
                acts[g]["nominees"],
                EXTRA,
            )


def jobs(external=False):
    content = sources()
    data = list(tasks(content, external))
    content("nomination/sweep/lock.json")
    for row in sw.locked():
        key = metadata("sweep", "gaussian", rho=row["rho"], seed=row["seed"])
        choices = {k: row["choices"][v] for k, v in FIELDS.items()}
        data.append((key, choices, row["menus"], row["scores"], None, None))
    ds.require(
        len(data) == len({tuple(x[0].values()) for x in data}) == 6140, "panel count"
    )
    return data


def inputs(job):
    meta, _, menu_hash, score_hash, scores, _ = job
    parameters = None
    if meta["study"] == "sweep":
        fit, valid, beta, cov = ds.simulate_inputs(meta["seed"], meta["rho"])
        w = ds.ridge(*fit)
        scores = ds.observed(w, valid)
        parameters = w, beta, cov
    menus = ds.freeze(*scores)
    ds.require(
        sw.fingerprint(scores) == score_hash and sw.fingerprint(menus) == menu_hash,
        meta,
    )
    return scores, menus, parameters


def select(job):
    key, old, menus_hash, score_hash, _, _ = job
    scores, _, _ = inputs(job)
    out = rr.segment(*scores)
    g = profile(out["global"])
    h = rr.costs(out, "restricted")
    initial = argmin(g["p0"])
    midpoint = ds.midpoint_risks(np.mean(scores, axis=0))
    picks = dict(
        g_all=argmin(g["p1"]),
        h_all=argmin(h["p1"]),
        g_mean=argmin(g["mean"]),
        h_mean=argmin(h["mean"]),
        initial=initial,
        g_tie=argmin(g["p1"], initial),
        h_tie=argmin(h["p1"], initial),
        center=argmin(ds.conditional(midpoint)["p1"]),
    )
    ds.require({k: picks[k] for k in old} == old, ("previous choices", key, picks, old))
    return dict(
        **key,
        scores=score_hash,
        menus=menus_hash,
        choices=picks,
        bound=float(out["bound"]),
    )


def write(path, raw):
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    ds.require(path.read_bytes() == raw, ("inconsistent replay", path))
    return ds.digest(path)


def encoded(obj):
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


def protocol():
    names = (
        "dispatch_sim",
        "dispatch_menu",
        "nom_sweep",
        "review_ties",
        "ref_risk",
        "segment",
    )
    src = Path(__file__).read_text(encoding="utf-8").split("\n# Scoring")[0]
    return dict(
        plan=PLAN,
        prior=PRIOR,
        files={n: ds.digest(BASE / f"code/{n}.py") for n in names},
        selector=sha256(src.encode()).hexdigest(),
        tolerance=ds.EPS,
        groups="zero-based",
    )


def lock(workers):
    version = protocol()
    records = list(sw.batch(select, jobs(), workers))
    OUT.mkdir(exist_ok=True)
    ds.require(version == protocol(), "selection code changed during run")
    key = write(OUT / "lock.json", encoded(dict(**version, records=records)))
    write(OUT / "lock.sha256", (key + "\n").encode())
    print("Verified", len(records), "validation decisions and menus.", key)


# Scoring


def score(work):
    job, record = work
    key, _, menus_hash, score_hash, _, test = job
    ds.require(all(record[k] == v for k, v in key.items()), key)
    ds.require(
        menus_hash == record["menus"] and score_hash == record["scores"],
        "changed input",
    )
    _, menus, parameters = inputs(job)
    if parameters is not None:
        test = ds.population(*parameters)
    picks = record["choices"]
    changed = int(picks["g_all"] != picks["h_all"])
    rows = []
    for metric, result in [("L", rr.locked(menus, *test)), ("Rv", rr.segment(*test))]:
        for target, ref in [("G", "global"), ("H", "restricted")]:
            values = rr.costs(result, ref)["p1"]
            out = {k: fmean(values[i] for i in ids) for k, ids in picks.items()}
            rows.append(
                dict(
                    **key,
                    metric=metric,
                    target=target,
                    **out,
                    changed=changed,
                    bound=result["bound"],
                )
            )
    return rows


def check_external(rows):
    """Compare the five shared global rules to previously released fold costs."""
    content = sources()

    def archived(name):
        return csv.DictReader(StringIO(content(name).decode("utf-8")))

    reference = {}

    def register(meta, metric, row, names=FIELDS):
        key = (*meta.values(), metric)
        ds.require(key not in reference, "duplicate archive row")
        reference[key] = {k: float(row[v]) for k, v in names.items()}

    for r in archived("review/ties/folds.csv"):
        if r["design"] in ("pc", "random") and r["metric"] in METRICS:
            register(
                metadata("original", r["design"], r["task"], int(r["fold"])),
                METRICS[r["metric"]],
                r,
            )
    for r in archived("nomination/tasks/folds.csv"):
        register(
            metadata("extra", r["regime"], r["task"], int(r["fold"])),
            r["metric"],
            r,
            EXTRA,
        )
    for r in archived("nomination/sweep/costs.csv"):
        register(
            metadata("sweep", "gaussian", rho=float(r["rho"]), seed=int(r["seed"])),
            r["metric"],
            r,
        )
    ds.require(len(rows) == 2 * len(reference) == 24560, "wrong inventory")
    error = 0.0
    for row in rows:
        if row["target"] == "G":
            key = tuple(
                row[k]
                for k in ("study", "split", "task", "fold", "rho", "seed", "metric")
            )
            for k, value in reference.pop(key).items():
                delta = abs(row[k] - value)
                ds.require(delta <= ds.EPS, ("previous outcome", key, k, delta))
                error = max(error, delta)
    ds.require(not reference, "missing observations")
    return error


def report(workers):
    key = (OUT / "lock.sha256").read_text(encoding="ascii").strip()
    spec = json.loads(verified(OUT / "lock.json", key))
    records = spec.pop("records")
    ds.require(spec == protocol(), "selector changed")
    inputs_and_choices = list(zip(jobs(external=True), records, strict=True))
    rows = [r for chunk in sw.batch(score, inputs_and_choices, workers) for r in chunk]
    error = check_external(rows)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    digest = write(OUT / "scores.csv", stream.getvalue().encode())
    audit = dict(
        lock=key,
        scores=digest,
        script=ds.digest(Path(__file__)),
        panels=len(records),
        rows=len(rows),
        prior_costs_compared=len(rows) // 2 * len(FIELDS),
        maximum_error=error,
        bound="Maximum across withdrawals of within-row range of G minus H risk. Checked on all validation and external tables.",
    )
    write(OUT / "audit.json", (json.dumps(audit, indent=2) + "\n").encode())
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["lock", "report"])
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    if args.stage == "lock":
        lock(args.workers)
    else:
        report(args.workers)
