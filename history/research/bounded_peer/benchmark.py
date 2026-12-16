"""Replay all 426 cases in two sequential processes, each on one thread.

Run with a new output directory, or reuse one to resume a matching protocol.
The paired evidence has the V2 schema with additional V3 bound diagnostics.
"""
import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from research.bounded_peer import selector
from research.fast_single import selector as v1
from research.peer_crossover import runner as clock
from research.peer_validation import benchmark as archive, external
from research.selective_peer import benchmark as previous, selector as v2
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
REFERENCE = previous.HERE / "evidence/paired.csv"
CASES, REPEATS = previous.CASES, previous.REPEATS
ARMS = ["v1", "v2", "v3", "unpruned", "marginal_fixed", "marginal_own", "F_v3", "random_v3", "full"]
COUNTS = ["evaluated", "positive", "k_lo", "k_hi", "resolved", "skipped", "zero"]
CLOCK = ["case_id", "arm", "timed_arm", "process", "repeat", "position", "select_ms", "total_ms"]


def protocol():
    # Inherit the V2 input registry, compiler artifacts, timing and source checks.
    spec = previous.protocol()
    files = [Path(__file__), Path(selector.__file__), Path(selector.prepare()._name),
             *HERE.glob("*.c"), *HERE.glob("*.h"), REFERENCE]
    spec["hashes"].update({p.relative_to(archive.ROOT).as_posix(): panels.bench.checksum(p) for p in files})
    spec.update(arms=ARMS, fixed_width="V3 training-only K supplied to marginal_fixed, F_v3 and random_v3. "
                "V1, V2, V3, unpruned V3 and marginal_own each compute their own K.")
    return spec


def warmup(case, i, panel, old):
    ref = old.loc[(i, "v1"), :]
    if (panel != ref.panel or case.key != tuple(ref[panels.KEY])
            or panels.input_hashes(case) != tuple(ref[list(panels.HASHES)])):
        raise ValueError(f"Archived inputs differ at {i}, {case.key}")
    cols, info = selector.select_v3(case.selection_X(), case.y, task=case.task, seed=case.seed)
    k = len(cols)
    counts = {name: int(info[name]) for name in COUNTS}
    if (not 1 <= counts["k_lo"] <= k <= counts["k_hi"] <= ref.p
            or counts["resolved"] not in (0, 1) or any(n < 0 or n > ref.p for n in counts.values())):
        raise ValueError(f"Invalid K bounds at {i}: {k}, {counts}")
    methods = dict(v1=v1.select_fast, v2=v2.select_v2, v3=selector.select_v3,
                   unpruned=selector.select_unpruned, marginal_own=v2.select_marginal,
                   marginal_fixed=partial(v2.select_marginal, width=k))
    calls, refs, quality = {}, {}, {}
    for arm in ARMS:
        label = "single" if arm in methods else arm
        calls[arm] = partial(clock.deploy, case, label, k, methods.get(arm))
        arrays = (cols, *case.predict(cols)) if arm == "v3" else calls[arm]()[0]
        support, pred, decision = arrays
        if (not 0 < len(support) <= ref.p or support[0] < 0 or support[-1] >= ref.p
                or not np.array_equal(support, np.unique(support))):
            raise ValueError(f"Invalid support at {i}, {arm}")
        score = float(case.score(pred, decision))
        if not np.isfinite(score):
            raise ValueError(f"Invalid score at {i}, {arm}")
        stats = dict(k=len(support), score=score, **dict(zip(
            clock.HASHES, (panels.bench.digest(a) if a is not None else "" for a in arrays))))
        if arm in ("v1", "v2", "full", "marginal_own"):
            before = old.loc[(i, arm), :]
            if any(stats[f] != before[f] for f in ("k", *clock.HASHES)) or abs(score - before.score) > 2e-12:
                raise ValueError(f"Archived predictions differ at {i}, {arm}")
        elif len(support) != k:
            raise ValueError(f"Width mismatch at {i}, {arm}")
        refs[arm], quality[arm] = arrays, stats
    compare_arrays(refs["v3"], refs["unpruned"])
    if k == quality["marginal_own"]["k"]:
        compare_arrays(refs["marginal_fixed"], refs["marginal_own"])
    return ref[archive.META].to_dict(), calls, refs, quality, counts


def measure(case, i, panel, old, process, folder):
    meta, calls, refs, quality, counts = warmup(case, i, panel, old)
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
                compare_arrays(arrays, refs["unpruned" if arm == "v3" else arm])
                if not 0 <= selection <= total or total <= 0:
                    raise ValueError(f"Invalid time at {i}, {arm}")
                writer.writerow(dict(**meta, **quality[arm], arm=arm, timed_arm=arm, process=process,
                                     repeat=rep, position=pos, select_ms=selection, total_ms=total,
                                     **(counts if arm == "v3" else {})))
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
    old = archive.read_csv(REFERENCE).set_index(["case_id", "arm"], drop=False)
    if not old.index.is_unique:
        raise ValueError("Repeated archived cases")
    seen = set()
    for case, i, panel in previous.inputs(pending):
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
    raw = pd.concat([archive.read_csv(base / f"pass{proc}/case-{i:03d}.csv")
                     for proc in (1, 2) for i in CASES], ignore_index=True)
    key = ["case_id", "arm"]
    expected = pd.MultiIndex.from_product([CASES, ARMS, [1, 2], range(REPEATS)])
    actual = pd.MultiIndex.from_frame(raw[key + ["process", "repeat"]])
    if not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError("Incorrect case, arm or timing coverage")
    constants = raw[[*archive.META, "arm", *archive.QUALITY, *COUNTS]].drop_duplicates()
    if constants.duplicated(key).any():
        raise ValueError("Inputs, predictions or pruning counts changed")
    times = raw.groupby(key + ["process"])[["select_ms", "total_ms"]].median().unstack()
    times.columns = [f"{name}{int(proc)}" for name, proc in times.columns]
    paired = constants.merge(times, on=key, validate="one_to_one").sort_values(key)
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "paired.csv", index=False)
    raw[CLOCK].to_csv(out / "raw-timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    spec = json.loads((base / "protocol.json").read_text(encoding="utf8"))
    spec.update(processes=[json.loads(p.read_text(encoding="utf8"))
                           for p in sorted(base.glob("pass*/process-*.json"))],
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
                subprocess.run([sys.executable, "-B", "-m", "research.bounded_peer.benchmark",
                                str(args.base), "--process", str(process)], check=True)
        summarize(args.base, args.out)
