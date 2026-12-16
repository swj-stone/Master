"""Two reversed single-thread runs with a warm-up and three measured rotations."""

import argparse
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from research.final_check.selector import chosen, prepare
from research.peer_crossover import runner as clock
from research.residual_peer.selector import select_unadjusted
from research.selective_peer.benchmark import inputs
from research.selective_peer.selector import select_marginal
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays

ARMS = ["peer", "previous", "matched", "automatic", "F_fixed", "random_fixed", "full"]
FIXED = {"matched", "F_fixed", "random_fixed"}
CONTROL = {"previous": "unadjusted", "automatic": "marginal_own", "full": "full"}
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "group_peer/evidence/paired.csv"


def cases(aux):
    if aux:
        from research.final_check.independent import cases as additional

        for j, case in enumerate(additional()):
            yield case, j, "confirmation"
    else:
        yield from inputs(set(range(426)))


def signature():
    files = [
        *HERE.glob("*.c"),
        HERE / "selector.py",
        Path(prepare()._name),
        Path(__file__),
        OLD,
    ]
    return {
        p.relative_to(HERE.parents[1]).as_posix(): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in files
    }


def process_run(base, run, aux):
    folder = base / f"pass{run}"
    folder.mkdir(parents=True, exist_ok=True)
    start = time()
    old = pd.read_csv(
        OLD, keep_default_na=False, float_precision="round_trip"
    ).set_index(["case_id", "arm"], drop=False)
    n = 0
    env = threadpool_info()
    if any(item["num_threads"] != 1 for item in env):
        raise ValueError("Expected one numerical thread")
    state = dict(
        arms=ARMS,
        versions=[
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            sklearn.__version__,
        ],
        files=signature(),
        confirmation=aux,
    )
    if aux:
        state["files"]["independent.py"] = hashlib.sha256(
            (HERE / "independent.py").read_bytes()
        ).hexdigest()
    protocol = base / "protocol.json"
    if not protocol.exists() and run == 1:
        protocol.write_text(json.dumps(state, indent=2))
    if state != json.loads(protocol.read_text()):
        raise ValueError("Protocol mismatch")
    for case, i, panel in cases(aux):
        n += 1
        target = folder / f"{i:04}.csv"
        if target.exists():
            continue
        meta = dict(
            panel=panel,
            case_id=i,
            dataset=case.key[1],
            fold=case.key[2],
            seed=case.seed,
            task=case.task,
            metric=case.metric,
            p=case.X.shape[1],
            n_train=len(case.y),
            n_test=len(case.truth),
            **dict(zip(panels.HASHES, panels.input_hashes(case))),
        )
        if not aux:
            ref = old.loc[(i, "full")]
            if any(
                str(ref[k]) != str(v)
                for k, v in meta.items()
                if k not in ("task", "n_test", "metric", "fold")
            ):
                raise ValueError(
                    (
                        i,
                        "input differs",
                        [
                            (k, ref[k], v)
                            for k, v in meta.items()
                            if str(ref[k]) != str(v)
                        ],
                    )
                )
            meta["task"] = ref.task
            meta["metric"] = ref.metric
        k = None
        calls, refs, quality = {}, {}, {}
        functions = {
            "peer": chosen,
            "previous": select_unadjusted,
            "automatic": select_marginal,
        }
        for arm in ARMS:
            if arm == "matched":
                functions[arm] = partial(select_marginal, width=k)
            fn = functions.get(arm)
            calls[arm] = partial(clock.deploy, case, "single" if fn else arm, k, fn)
            arrays = calls[arm]()[0]
            cols, pred, decision = arrays
            if arm == "peer":
                k = len(cols)
            if (
                not np.array_equal(np.unique(cols), cols)
                or not 0 <= cols[0] <= cols[-1] < case.X.shape[1]
            ):
                raise ValueError("Invalid selection")
            if arm in FIXED and len(cols) != k:
                raise ValueError("Width mismatch")
            refs[arm] = arrays
            quality[arm] = dict(
                k=len(cols),
                score=float(case.score(pred, decision)),
                **dict(
                    zip(
                        clock.HASHES,
                        (
                            panels.bench.digest(v) if v is not None else ""
                            for v in arrays
                        ),
                    )
                ),
            )
            if not np.isfinite(quality[arm]["score"]):
                raise ValueError("Nonfinite score")
            if arm in CONTROL and not aux:
                archived = old.loc[(i, CONTROL[arm])]
                if any(archived[key] != v for key, v in quality[arm].items()):
                    raise ValueError((i, arm, "control mismatch"))
        order = np.random.default_rng([624031, i]).permutation(ARMS)
        records = []
        for rep in range(3):
            schedule = np.roll(order, rep * len(ARMS) // 3)
            for pos, arm in enumerate(schedule if run == 1 else schedule[::-1]):
                arrays, sel, total = calls[arm]()
                compare_arrays(arrays, refs[arm])
                if not 0 <= sel <= total or not total > 0:
                    raise ValueError("Invalid timer")
                records.append(
                    dict(
                        **meta,
                        arm=arm,
                        **quality[arm],
                        process=run,
                        repeat=rep,
                        position=pos,
                        select_ms=sel,
                        total_ms=total,
                    )
                )
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        os.replace(tmp, target)
        if n % 50 == 0:
            print(run, n, round(time() - start, 1), flush=True)
    receipt = dict(start=start, end=time(), count=n, threads=env, pid=os.getpid())
    (folder / f"receipt-{os.getpid()}.json").write_text(json.dumps(receipt, indent=2))
    print(f"Pass {run} completed, {n} cases", flush=True)


def combine(base, out, aux):
    rows = []
    for run in (1, 2):
        for path in sorted((base / f"pass{run}").glob("*.csv")):
            with path.open(encoding="utf8") as f:
                rows.extend(csv.DictReader(f))
    raw = pd.DataFrame(rows)
    fields = ["case_id", "p", "n_train", "n_test", "k", "process", "repeat", "position"]
    raw[fields] = raw[fields].astype(int)
    keys = ["case_id", "arm"]
    n = raw.case_id.nunique()
    if (
        (not aux and n != 426)
        or set(raw.case_id) != set(range(n))
        or set(raw.arm) != set(ARMS)
    ):
        raise ValueError("Bad grid")
    k = keys + ["process", "repeat"]
    target = pd.MultiIndex.from_product([range(n), ARMS, [1, 2], range(3)])
    actual = pd.MultiIndex.from_frame(raw[k])
    if (
        not actual.is_unique
        or len(target) != len(actual)
        or not target.difference(actual).empty
    ):
        raise ValueError("Incomplete repetitions")
    order = raw.pivot(index=keys + ["repeat"], columns="process", values="position")
    if (
        not order.sum(axis=1).eq(len(ARMS) - 1).all()
        or raw.duplicated(["case_id", "process", "repeat", "position"]).any()
    ):
        raise ValueError("Invalid reverse order")
    constant = raw.drop(
        columns=["process", "repeat", "position", "select_ms", "total_ms"]
    ).drop_duplicates()
    if (
        len(constant) != n * len(ARMS)
        or len(constant[["case_id", *panels.HASHES]].drop_duplicates()) != n
    ):
        raise ValueError("Cross-process predictions or inputs differ")
    cols = ["select_ms", "total_ms"]
    raw[cols] = raw[cols].astype(float)
    times = raw.groupby(keys + ["process"])[cols].median().unstack()
    times.columns = [f"{k}{p}" for k, p in times.columns]
    paired = constant.merge(times, on=keys, validate="one_to_one").sort_values(keys)
    out.mkdir(parents=True, exist_ok=False)
    paired.to_csv(out / "paired.csv", index=False)
    raw[k + ["position", *cols]].to_csv(
        out / "clocks.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    meta = json.loads((base / "protocol.json").read_text())
    meta["processes"] = [
        json.loads(p.read_text()) for p in base.glob("pass*/receipt*.json")
    ]
    meta["rows"] = len(raw)
    meta["digests"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv*")
    }
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=int, choices=(1, 2))
    p.add_argument("--aux", action="store_true")
    args = p.parse_args()
    if args.run:
        with threadpool_limits(1):
            process_run(args.base, args.run, args.aux)
    else:
        for run in (1, 2):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "research.final_check.benchmark",
                    *sys.argv[1:],
                    "--run",
                    str(run),
                ],
                check=True,
            )
        combine(args.base, args.out, args.aux)
