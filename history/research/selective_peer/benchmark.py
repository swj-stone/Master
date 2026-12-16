"""Replay 405 main and 21 supplementary cases using two independent clocks.

Run `python -m research.selective_peer.benchmark RUN --out EVIDENCE` to run
both processes sequentially and export results. Identical invocations resume
from complete per-case CSVs. Use a fresh RUN after changing any measured code.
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

from research.fast_single import runner, selector as v1
from research.peer_crossover import runner as clock
from research.peer_validation import benchmark as archive, external, marginal
from research.selective_peer import selector
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
REFERENCES = (archive.HERE / "evidence/paired.csv", external.EVIDENCE / "paired.csv")
ARMS = ["v1", "v2", "unpruned", "marginal_fixed", "marginal_own", "F_v2", "random_v2", "full"]
COUNTS = ["evaluated", "positive"]
CASES = range(426)
REPEATS = archive.REPEATS


def protocol():
    external.verify_sources()
    spec = runner.protocol(REPEATS, v1)
    files = [Path(__file__), Path(selector.__file__), Path(selector.prepare()._name),
             Path(marginal.__file__), archive.HERE / "marginal.c", Path(marginal.prepare()._name),
             Path(archive.__file__), Path(external.__file__), *HERE.glob("*.c"), *HERE.glob("*.h"),
             external.EVIDENCE / "design.json", *REFERENCES]
    spec["hashes"].update({p.relative_to(archive.ROOT).as_posix(): panels.bench.checksum(p) for p in files})
    spec.update(arms=ARMS, cases=len(CASES), repetitions=REPEATS,
                fixed_width="V2 training-only K is supplied to marginal_fixed, F_v2 and random_v2. "
                            "The unpruned and marginal_own arms compute K independently.",
                timing="One warm-up and three rotated repetitions per case and arm. Process 2 "
                       "reverses each schedule. Each clock runs from selection through prediction. "
                       "Scoring and consistency checks are outside the timed interval.")
    return spec


def inputs(pending):
    if pending.intersection(range(417)):
        for case, row, panel in archive.cases(pending):
            yield case, int(row["case_id"]), panel
    if pending.intersection(range(417, 426)):
        for i, (case, _) in enumerate(external.cases(), 417):
            if i in pending:
                yield case, i, "new_holdout"


def warmup(case, case_id, panel, old):
    ref = old.loc[case_id, "fast"]
    if (panel != ref.panel or case.key != tuple(ref[panels.KEY])
            or panels.input_hashes(case) != tuple(ref[list(panels.HASHES)])):
        raise ValueError(f"Input mismatch: {case_id}, {case.key}")
    meta = ref[archive.META].to_dict()
    # Collect screening counts during warm-up without adding a callback to the clock.
    cols, info = selector.select_v2(case.selection_X(), case.y, task=case.task, seed=case.seed)
    width = len(cols)
    counts = {name: int(info[name]) for name in COUNTS}
    if any(n < 0 or n > ref.p for n in counts.values()):
        raise ValueError(f"Unexpected screening counts: {case.key}, {counts}")
    selectors = dict(v1=v1.select_fast, v2=selector.select_v2, unpruned=selector.select_unpruned,
                     marginal_own=selector.select_marginal,
                     marginal_fixed=partial(selector.select_marginal, width=width))
    calls, refs, quality = {}, {}, {}
    for arm in ARMS:
        label = "single" if arm in selectors else arm
        calls[arm] = partial(clock.deploy, case, label, width, selectors.get(arm))
        arrays = (cols, *case.predict(cols)) if arm == "v2" else calls[arm]()[0]
        support, prediction, decision = arrays
        if (not 0 < len(support) <= ref.p or support[0] < 0 or support[-1] >= ref.p
                or not np.array_equal(support, np.unique(support))):
            raise ValueError(f"Invalid support: {case.key}, {arm}")
        if arm not in ("v1", "full") and len(support) != width:
            raise ValueError(f"Width mismatch: {case.key}, {arm}")
        score = float(case.score(prediction, decision))
        if not np.isfinite(score):
            raise ValueError(f"Invalid score: {case.key}, {arm}")
        stats = dict(k=len(support), score=score, **dict(zip(
            clock.HASHES, (panels.bench.digest(a) if a is not None else "" for a in arrays))))
        if arm in ("v1", "full"):
            baseline = ref if arm == "v1" else old.loc[case_id, "full"]
            if any(stats[f] != baseline[f] for f in ("k", *clock.HASHES)) or abs(score - baseline.score) > 2e-12:
                raise ValueError(f"Archived predictions differ: {case.key}, {arm}")
        refs[arm], quality[arm] = arrays, stats
    compare_arrays(refs["v2"], refs["unpruned"])
    compare_arrays(refs["marginal_fixed"], refs["marginal_own"])
    return meta, calls, refs, quality, counts


def measure(case, case_id, panel, old, process, folder):
    meta, calls, refs, quality, counts = warmup(case, case_id, panel, old)
    path = folder / f"case-{case_id:03d}.csv"
    if process == 2:
        previous = clock.read_quality(folder.parent / "pass1" / path.name)
        if previous != {a: tuple(row[f] for f in archive.QUALITY) for a, row in quality.items()}:
            raise ValueError(f"Independent process predictions differ: {case.key}")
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
                    raise ValueError(f"Invalid time: {case.key}, {arm}")
                writer.writerow(dict(**meta, **quality[arm], arm=arm, timed_arm=arm, process=process,
                                     repeat=rep, position=pos, select_ms=selection, total_ms=total,
                                     **(counts if arm == "v2" else {})))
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
    old = pd.concat([archive.read_csv(f) for f in REFERENCES]).set_index(["case_id", "arm"]).sort_index()
    old["case_id"] = old.index.get_level_values("case_id")
    seen = set()
    for case, i, panel in inputs(pending):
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
    raw[[*key, "timed_arm", "process", "repeat", "position", "select_ms", "total_ms"]].to_csv(
        out / "raw-timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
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
                subprocess.run([sys.executable, "-B", "-m", "research.selective_peer.benchmark",
                                str(args.base), "--process", str(process)], check=True)
        summarize(args.base, args.out)
