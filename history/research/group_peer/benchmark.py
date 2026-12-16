"""Time V16 and three width-matched controls alongside all twenty V15 benchmark arms."""
import argparse
import csv
from functools import partial
import json
from operator import index
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from research.bounded_peer.benchmark import CLOCK
from research.peer_crossover import runner as clock
from research.peer_validation import benchmark as archive, external
from research.triage_peer import benchmark as previous
from research.selective_peer import benchmark as registry, selector as v2
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
REFERENCE = previous.HERE / "evidence/paired.csv"
CASES, REPEATS = previous.CASES, previous.REPEATS
MATCHED = {"marginal_v16": "marginal_v15", "F_v16": "F_v15", "random_v16": "random_v15"}
ARMS = [*previous.ARMS, "v16", *MATCHED]
COUNTS = [*previous.COUNTS, "offered", "checked", "n_group"]
KEY = previous.KEY


def protocol():
    from research.group_peer import selector

    if tuple(COUNTS) != tuple(selector.COUNTERS):
        raise ValueError("Unexpected V16 diagnostics")
    spec = previous.protocol()
    files = [Path(__file__), Path(selector.__file__), Path(selector.prepare()._name),
             HERE / "group.c", *HERE.glob("*.h"), REFERENCE]
    spec["hashes"].update({p.relative_to(archive.ROOT).as_posix(): panels.bench.checksum(p) for p in files})
    spec.update(arms=ARMS,
                fixed_width="V4 training-only K supplied to marginal_fixed, F_v3 and random_v3. "
                "V6 unadjusted and V7 through V14 compute K independently and must match V4. "
                "V15 and V16 choose their own K, subject to K15 <= K16 <= K8. The marginal, F "
                "and random controls with suffix _v15 or _v16 receive the corresponding K "
                "before timing. All twenty-four arms run independently, even at equal widths.",
                diagnostics="V16 warm-up counters. screened, expanded, proposed, accepted, n_validation "
                "and lambda_id retain the V15 decision. offered is K8 minus K15. deleted is K8 minus "
                "K16. checked indicates a group assessment and n_group counts its training rows.")
    return spec


def reference():
    """Retain all historical warm-up diagnostics for the nested reference checks."""
    old = archive.read_csv(REFERENCE).set_index(KEY, drop=False)
    expected = pd.MultiIndex.from_product([CASES, previous.ARMS])
    if not old.index.is_unique or len(old) != len(expected) or len(expected.difference(old.index)):
        raise ValueError("Duplicate or missing V15 reference cases")
    prior = previous.reference()
    fields = [*archive.META, *archive.QUALITY]
    if not old.loc[prior.index, fields].equals(prior[fields]):
        raise ValueError("The V14 and V15 archives disagree on their shared controls")
    added = old.loc[~old.index.isin(prior.index)].copy()
    for field in previous.COUNTS:
        added[field] = pd.to_numeric(added[field], errors="raise")
    return pd.concat([prior, added]).sort_index()


def warmup(case, i, panel, old):
    from research.group_peer import selector

    meta, calls, refs, quality = previous.warmup(case, i, panel, old)
    for arm in ("v15", *previous.MATCHED):
        prior = old.loc[(i, arm), :]
        if (not prior[archive.META].equals(old.loc[(i, "v4"), archive.META])
                or any(quality[arm][f] != prior[f] for f in archive.QUALITY)):
            raise ValueError(f"Archived V15 inputs or predictions differ at {i}, {arm}")
    # Remove counters from the V15 row before serializing the V16 diagnostics.
    control = {f: quality["v15"].pop(f) for f in previous.COUNTS}
    if any(control[f] != old.at[(i, "v15"), f] for f in control):
        raise ValueError(f"Archived V15 counters differ at {i}")

    base, narrow = refs["v8"][0], refs["v15"][0]
    cols, info = selector.select_v16(case.selection_X(), case.y, task=case.task, seed=case.seed)
    k, p = len(cols), case.X.shape[1]
    counts = {field: index(info[field]) for field in COUNTS}
    if (not len(narrow) <= k <= len(base)
            or not np.isin(narrow, cols).all()
            or np.setdiff1d(cols, base, assume_unique=True).size != control["accepted"]
            or any(counts[f] != control[f] for f in control if f != "deleted")
            or counts["offered"] != control["deleted"] or counts["deleted"] != len(base)-k
            or counts["checked"] not in (0, 1) or counts["checked"] > counts["offered"]
            or not 0 <= counts["n_group"] <= counts["checked"]*max(0, min(384, len(case.y)-384))):
        raise ValueError(f"Inconsistent V16 support or counters at {i}: {counts}")

    methods = {"v16": selector.select_v16, "marginal_v16": partial(v2.select_marginal, width=k)}
    for arm in ("v16", *MATCHED):
        label = "single" if arm in methods else arm
        calls[arm] = partial(clock.deploy, case, label, k, methods.get(arm))
        arrays = (cols, *case.predict(cols)) if arm == "v16" else calls[arm]()[0]
        selected, pred, decision = arrays
        if (len(selected) != k or selected[0] < 0 or selected[-1] >= p
                or not np.array_equal(selected, np.unique(selected))):
            raise ValueError(f"Invalid support or width at {i}, {arm}")
        score = float(case.score(pred, decision))
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite score at {i}, {arm}")
        if arm in MATCHED:
            if k == len(narrow):
                compare_arrays(arrays, refs[MATCHED[arm]])
            if k == len(base):
                compare_arrays(arrays, refs[previous.MATCHED[MATCHED[arm]]])
        if arm == "marginal_v16" and k == len(refs["marginal_own"][0]):
            compare_arrays(arrays, refs["marginal_own"])
        hashes = {name: panels.bench.digest(a) if a is not None else ""
                  for name, a in zip(clock.HASHES, arrays)}
        quality[arm] = dict(k=k, score=score, **hashes)
        if arm == "v16":
            quality[arm].update(counts)
        refs[arm] = arrays
    return meta, calls, refs, quality


def measure(case, i, panel, old, process, folder):
    meta, calls, refs, quality = warmup(case, i, panel, old)
    path = folder / f"case-{i:03d}.csv"
    if process == 2:
        first = clock.read_quality(folder.parent / "pass1" / path.name)
        if first != {a: tuple(row[f] for f in archive.QUALITY) for a, row in quality.items()}:
            raise ValueError(f"Independent process predictions differ at {i}")
    order = np.random.default_rng([216712, *case.key[2:]]).permutation(ARMS)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=archive.FIELDS + COUNTS)
        writer.writeheader()
        for rep in range(REPEATS):
            schedule = np.roll(order, rep * len(ARMS) // REPEATS)
            for pos, arm in enumerate(schedule if process == 1 else schedule[::-1]):
                arrays, selection, total = calls[arm]()
                compare_arrays(arrays, refs[arm])
                if not 0 <= selection <= total or total <= 0:
                    raise ValueError(f"Invalid time at {i}, {arm}")
                writer.writerow(dict(**meta, **quality[arm], arm=arm, timed_arm=arm, process=process,
                                     repeat=rep, position=pos, select_ms=selection, total_ms=total))
    os.replace(temporary, path)


def run(base, process):
    folder = base / f"pass{process}"
    folder.mkdir(parents=True, exist_ok=True)
    spec = protocol()
    manifest = base / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != spec:
            raise ValueError("Protocol changed. Use a fresh run directory.")
    elif process == 1:
        external.write_json(manifest, spec)
    else:
        raise ValueError("First timing process required")
    pending = {i for i in CASES if not (folder / f"case-{i:03d}.csv").is_file()}
    if not pending:
        return
    trace = dict(pid=os.getpid(), started=archive.now(), executable=sys.executable,
                 threads=threadpool_info(), pending=len(pending), process=process)
    if any(item["num_threads"] != 1 for item in trace["threads"]):
        raise RuntimeError("Single-threaded numerical libraries required")
    receipt = folder / f"process-{os.getpid()}.json"
    external.write_json(receipt, trace)
    old = reference()
    seen = set()
    for case, i, panel in registry.inputs(pending):
        if i in seen or i not in pending:
            raise ValueError(f"Unexpected case {i}")
        measure(case, i, panel, old, process, folder)
        seen.add(i)
        if len(seen) % 20 == 0 or i >= 417:
            print(f"{archive.now()} pass {process}: {len(seen)}/{len(pending)} {case.key}", flush=True)
    if seen != pending:
        raise ValueError(f"Missing cases: {pending - seen}")
    trace.update(finished=archive.now(), cases=len(seen))
    external.write_json(receipt, trace)


def summarize(base, out):
    spec = json.loads((base / "protocol.json").read_text(encoding="utf8"))
    if spec != protocol():
        raise ValueError("Cannot combine timings from a changed protocol")
    raw = pd.concat([archive.read_csv(base / f"pass{proc}/case-{i:03d}.csv")
                     for proc in (1, 2) for i in CASES], ignore_index=True)
    if not (np.isfinite(raw.total_ms) & raw.total_ms.gt(0)
            & raw.select_ms.between(0, raw.total_ms) & np.isfinite(raw.score)).all():
        raise ValueError("Invalid timing or score")
    expected = pd.MultiIndex.from_product([CASES, ARMS, [1, 2], range(REPEATS)])
    actual = pd.MultiIndex.from_frame(raw[KEY + ["process", "repeat"]])
    if not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError("Incorrect case, arm or timing coverage")
    schedule = raw.pivot(index=KEY + ["repeat"], columns="process", values="position")
    if (not (schedule[1] + schedule[2]).eq(len(ARMS) - 1).all()
            or not raw.arm.eq(raw.timed_arm).all()
            or not raw.position.isin(range(len(ARMS))).all()
            or raw.duplicated(["case_id", "process", "repeat", "position"]).any()):
        raise ValueError("Invalid paired schedule")
    constants = raw[[*archive.META, "arm", *archive.QUALITY, *COUNTS]].drop_duplicates()
    if constants.duplicated(KEY).any():
        raise ValueError("Inputs, selections, predictions or V16 counters changed")
    if constants[archive.META].drop_duplicates().case_id.duplicated().any():
        raise ValueError("Methods measured on different inputs")
    times = raw.groupby(KEY + ["process"])[["select_ms", "total_ms"]].median().unstack()
    times.columns = [f"{name}{int(proc)}" for name, proc in times.columns]
    paired = constants.merge(times, on=KEY, validate="one_to_one").sort_values(KEY)
    fields = [*archive.META, *archive.QUALITY]
    prior = archive.read_csv(REFERENCE).set_index(KEY, drop=False)
    if not paired.set_index(KEY, drop=False).loc[prior.index, fields].equals(prior[fields]):
        raise ValueError("Paired controls differ from the V15 archive")
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "paired.csv", index=False)
    times = raw[CLOCK].astype({name: "int64" for name in ("case_id", "process", "repeat", "position")})
    times.to_csv(out / "raw-timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    receipts = [json.loads(p.read_text(encoding="utf8")) for p in base.glob("pass*/process-*.json")]
    spec.update(processes=sorted(receipts, key=lambda r: (r["process"], r["started"])),
                case_arms=len(paired), raw_rows=len(raw),
                paired_sha256=panels.bench.checksum(out / "paired.csv"),
                raw_sha256=panels.bench.checksum(out / "raw-timings.csv.gz"))
    external.write_json(out / "protocol.json", spec)
    print(f"Verified {len(paired)} case-method rows and {len(raw)} timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--process", choices=(1, 2), type=int)
    action.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.process:
        with threadpool_limits(1):
            run(args.base, args.process)
    else:
        if not args.summarize:
            for process in (1, 2):
                subprocess.run([sys.executable, "-B", "-m", "research.group_peer.benchmark",
                                str(args.base), "--process", str(process)], check=True)
        summarize(args.base, args.out)
