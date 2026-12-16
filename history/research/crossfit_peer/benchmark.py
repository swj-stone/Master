"""Time V8 and nine controls on the 426 archived V7 train/test configurations."""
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
from research.crossfit_peer import selector
from research.fast_single import selector as v1
from research.fused_peer import selector as v4
from research.innovation_peer import benchmark as previous, selector as v7
from research.peer_crossover import runner as clock
from research.peer_validation import benchmark as archive, external
from research.residual_peer import selector as v6
from research.selective_peer import benchmark as registry, selector as v2
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
REFERENCE = previous.HERE / "evidence/paired.csv"
CASES, REPEATS = previous.CASES, previous.REPEATS
ARMS = ["v1", "v4", "unadjusted", "v7", "v8", "marginal_fixed", "marginal_own",
        "F_v3", "random_v3", "full"]
COUNTS = ["proposed", "checked", "accepted", "rejected", "n_validation"]
KEY = previous.KEY


def protocol():
    spec = previous.protocol()
    files = [Path(__file__), Path(selector.__file__), Path(selector.prepare()._name),
             *HERE.glob("*.c"), *HERE.glob("*.h"), REFERENCE]
    spec["hashes"].update({p.relative_to(archive.ROOT).as_posix(): panels.bench.checksum(p) for p in files})
    spec.update(arms=ARMS, fixed_width="V4 training-only K supplied to marginal_fixed, F_v3 and "
                "random_v3. V6 unadjusted, V7 and V8 compute K independently and must match V4.",
                diagnostics="V8 warm-up only. Below 416 training rows, V8 returns V4 without proposals. "
                "Otherwise all V6 unadjusted swaps relative to V4 are checked on up to 384 other rows.")
    return spec


def reference():
    old = archive.read_csv(REFERENCE).set_index(KEY, drop=False)
    expected = pd.MultiIndex.from_product([CASES, sorted(set(ARMS) - {"v8"})])
    if not old.index.is_unique or len(expected.difference(old.index)):
        raise ValueError("Duplicate or missing V7 reference cases")
    return old


def check_swaps(i, refs, counts, n):
    base, proposed, chosen = (refs[arm][0] for arm in ("v4", "unadjusted", "v8"))
    if n < 416:
        if any(counts[name] for name in COUNTS) or not np.array_equal(base, chosen):
            raise ValueError(f"Expected V4 fallback at {i}")
        return
    additions = np.setdiff1d(proposed, base, assume_unique=True)
    accepted = np.setdiff1d(chosen, base, assume_unique=True)
    # Both the newly admitted columns and the displaced incumbents must
    # belong to the changes proposed by the independently measured V6.
    kept = np.intersect1d(base, proposed, assume_unique=True)
    if (not np.isin(accepted, additions, assume_unique=True).all()
            or not np.isin(kept, chosen, assume_unique=True).all()):
        raise ValueError(f"V8 changed columns outside the V6 proposal at {i}")
    rows = min(384, n - 384)
    if (counts["proposed"] != additions.size or counts["checked"] != additions.size
            or counts["accepted"] != accepted.size
            or counts["rejected"] != additions.size - accepted.size
            or counts["n_validation"] not in ((rows,) if additions.size else (0, rows))):
        raise ValueError(f"Invalid V8 counters at {i}: {counts}")


def warmup(case, i, panel, old):
    ref = old.loc[(i, "v4"), :]
    if (panel != ref.panel or case.key != tuple(ref[panels.KEY])
            or panels.input_hashes(case) != tuple(ref[list(panels.HASHES)])):
        raise ValueError(f"Archived inputs differ at {i}, {case.key}")
    k = int(ref.k)
    selectors = dict(v1=v1.select_fast, v4=v4.select_v4, unadjusted=v6.select_unadjusted,
                     v7=v7.select_v7, v8=selector.select_v8,
                     marginal_own=v2.select_marginal,
                     marginal_fixed=partial(v2.select_marginal, width=k))
    calls, refs, quality = {}, {}, {}
    for arm in ARMS:
        label = "single" if arm in selectors else arm
        calls[arm] = partial(clock.deploy, case, label, k, selectors.get(arm))
        counts = {}
        if arm == "v8":
            cols, info = selectors[arm](case.selection_X(), case.y, task=case.task, seed=case.seed)
            counts = {name: index(info[name]) for name in COUNTS}
            if min(counts.values()) < 0:
                raise ValueError(f"Negative counter at {i}, {arm}: {counts}")
            arrays = (cols, *case.predict(cols))
        else:
            arrays = calls[arm]()[0]
        cols, pred, decision = arrays
        if (not 0 < len(cols) <= ref.p or cols[0] < 0 or cols[-1] >= ref.p
                or not np.array_equal(cols, np.unique(cols))):
            raise ValueError(f"Invalid support at {i}, {arm}")
        if arm not in ("v1", "marginal_own", "full") and len(cols) != k:
            raise ValueError(f"Width mismatch at {i}, {arm}")
        score = float(case.score(pred, decision))
        if not np.isfinite(score):
            raise ValueError(f"Invalid score at {i}, {arm}")
        stats = dict(k=len(cols), score=score, **counts, **dict(zip(
            clock.HASHES, (panels.bench.digest(a) if a is not None else "" for a in arrays))))
        if arm != "v8":
            before = old.loc[(i, arm), :]
            if (not before[archive.META].equals(ref[archive.META])
                    or any(stats[f] != before[f] for f in ("k", *clock.HASHES))
                    or abs(score - before.score) > 2e-12):
                raise ValueError(f"Archived predictions differ at {i}, {arm}")
        refs[arm], quality[arm] = arrays, stats
    check_swaps(i, refs, quality["v8"], len(case.y))
    return ref[archive.META].to_dict(), calls, refs, quality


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
        raise ValueError("Inputs, selections, predictions or validation counts changed")
    if constants[archive.META].drop_duplicates().case_id.duplicated().any():
        raise ValueError("Methods measured on different inputs")
    times = raw.groupby(KEY + ["process"])[["select_ms", "total_ms"]].median().unstack()
    times.columns = [f"{name}{int(proc)}" for name, proc in times.columns]
    paired = constants.merge(times, on=KEY, validate="one_to_one").sort_values(KEY)
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "paired.csv", index=False)
    raw[CLOCK].to_csv(out / "raw-timings.csv.gz", index=False,
                      compression={"method": "gzip", "mtime": 0})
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
                subprocess.run([sys.executable, "-B", "-m", "research.crossfit_peer.benchmark",
                                str(args.base), "--process", str(process)], check=True)
        summarize(args.base, args.out)
