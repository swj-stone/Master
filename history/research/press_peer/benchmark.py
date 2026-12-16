"""Time V13 and all fourteen prior methods on the same 426 archived inputs."""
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
from research.selective_peer import benchmark as registry
from research.vote_peer import benchmark as previous
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
REFERENCE = previous.HERE / "evidence/paired.csv"
CASES, REPEATS = previous.CASES, previous.REPEATS
ARMS = [*previous.ARMS, "v13"]
COUNTS = ["proposed", "accepted", "wide", "generated", "n_validation", "fresh", "base_swaps"]
KEY = previous.KEY


def protocol():
    from research.press_peer import selector

    spec = previous.protocol()
    spec["v12_parameters"] = {name: spec.pop(name) for name in ("rho", "penalty", "limit", "policy")}
    files = [Path(__file__), HERE / "calibrate.py", Path(selector.__file__),
             Path(selector.prepare()._name), *HERE.glob("*.c"), *HERE.glob("*.h"), REFERENCE]
    spec["hashes"].update({p.relative_to(archive.ROOT).as_posix(): panels.bench.checksum(p) for p in files})
    spec.update(arms=ARMS, z=selector.DEFAULT_Z, wide=selector.DEFAULT_WIDE, cap=selector.DEFAULT_CAP,
                min_extra=selector.MIN_EXTRA, sketch_rows=selector.ROWS,
                fixed_width="V4 training-only K supplied to marginal_fixed, F_v3 and random_v3. "
                "V6 unadjusted and V7 through V13 compute K independently and must match V4.",
                diagnostics="V13 counters collected during warm-up. Proposals are V12 exchanges "
                "from V4 or additional pairs from high-dimensional search. Accepted counts "
                "actual replacements relative to V4. n_validation counts training rows used "
                "for PRESS, fresh marks validation rows disjoint from discovery.")
    return spec


def reference():
    old = archive.read_csv(REFERENCE).set_index(KEY, drop=False)
    expected = pd.MultiIndex.from_product([CASES, previous.ARMS])
    if not old.index.is_unique or len(old) != len(expected) or len(expected.difference(old.index)):
        raise ValueError("Duplicate or missing V12 reference cases")
    # Each archived table retains only its newest diagnostics. The nested
    # warm-up checks V9 through V11, so restore their original counters.
    prior = previous.reference()
    fields = [*archive.META, *archive.QUALITY]
    if not old.loc[prior.index, fields].equals(prior[fields]):
        raise ValueError("The V11 and V12 archives disagree on their shared controls")
    for field in previous.COUNTS:
        old[field] = pd.to_numeric(old[field], errors="raise")
    counters = [name for name in previous.COUNTS if name in prior]
    old.loc[prior.index, counters] = prior[counters].to_numpy()
    return old


def warmup(case, i, panel, old):
    from research.press_peer import selector

    meta, calls, refs, quality = previous.warmup(case, i, panel, old)
    prior = old.loc[(i, "v12"), :]
    control = quality["v12"]
    if (not prior[archive.META].equals(old.loc[(i, "v4"), archive.META])
            or any(control[f] != prior[f] for f in (*archive.QUALITY, *previous.COUNTS))):
        raise ValueError(f"Archived V12 inputs, diagnostics or predictions differ at {i}")
    for name in previous.COUNTS:
        del control[name]

    base = refs["v4"][0]
    cols, info = selector.select_v13(case.selection_X(), case.y, task=case.task, seed=case.seed)
    k, p = len(base), case.X.shape[1]
    if (not len(cols) == k == len(refs["v1"][0]) or cols[0] < 0 or cols[-1] >= p
            or not np.array_equal(cols, np.unique(cols))):
        raise ValueError(f"Invalid V13 support or width at {i}")
    counts = {field: index(info[field]) for field in COUNTS}
    proposed, accepted, wide, generated, n_validation, fresh, base_swaps = counts.values()
    actual = np.setdiff1d(cols, base, assume_unique=True).size
    has_extra = len(case.y) >= selector.ROWS + selector.MIN_EXTRA
    expected_rows = min(selector.ROWS, len(case.y) - selector.ROWS*fresh) if proposed else 0
    if (wide not in (0, 1) or fresh != int(proposed > 0 and has_extra)
            or base_swaps != prior["exchanged"] or (wide and (base_swaps or p < selector.DEFAULT_WIDE))
            or not 0 <= generated <= selector.DEFAULT_CAP * wide
            or not 0 <= actual == accepted <= proposed == base_swaps + generated <= min(k, p-k)
            or n_validation != expected_rows):
        raise ValueError(f"Inconsistent V13 counters at {i}: {counts}")
    if base_swaps:
        v12 = refs["v12"][0]
        stable = np.intersect1d(base, v12, assume_unique=True)
        if not np.isin(stable, cols).all() or not np.isin(cols, np.union1d(base, v12)).all():
            raise ValueError(f"V13 changed columns outside the V12 proposals at {i}")

    arrays = (cols, *case.predict(cols))
    score = float(case.score(*arrays[1:]))
    if not np.isfinite(score):
        raise ValueError(f"Nonfinite V13 score at {i}")
    hashes = {name: panels.bench.digest(a) if a is not None else ""
              for name, a in zip(clock.HASHES, arrays)}
    calls["v13"] = partial(clock.deploy, case, "single", k, selector.select_v13)
    quality["v13"] = dict(k=k, score=score, **counts, **hashes)
    refs["v13"] = arrays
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
        raise ValueError("Inputs, selections, predictions or V13 counters changed")
    if constants[archive.META].drop_duplicates().case_id.duplicated().any():
        raise ValueError("Methods measured on different inputs")
    times = raw.groupby(KEY + ["process"])[["select_ms", "total_ms"]].median().unstack()
    times.columns = [f"{name}{int(proc)}" for name, proc in times.columns]
    paired = constants.merge(times, on=KEY, validate="one_to_one").sort_values(KEY)
    fields = [*archive.META, *archive.QUALITY]
    prior = archive.read_csv(REFERENCE).set_index(KEY, drop=False)
    if not paired.set_index(KEY, drop=False).loc[prior.index, fields].equals(prior[fields]):
        raise ValueError("Paired controls differ from the V12 archive")
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "paired.csv", index=False)
    times = raw[CLOCK].astype({name: "int64" for name in ("case_id", "process", "repeat", "position")})
    times.to_csv(out / "raw-timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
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
                subprocess.run([sys.executable, "-B", "-m", "research.press_peer.benchmark",
                                str(args.base), "--process", str(process)], check=True)
        summarize(args.base, args.out)
