r"""Offline, single-thread replay of the released predictions, excluding all clocks.

Run from history with .\thesis-python.ps1 -m research.final_check.replay_predictions.
Requires the original local datasets and native selector libraries.
"""

import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from research.final_check.independent import cases as additional
from research.final_check.selector import chosen, prepare
from research.selective_peer.benchmark import inputs
from research.selective_peer.selector import select_marginal
from research.wide_blocks import panels

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "paper/minpi-lowdim/final/results.csv"
ARMS = ("peer", "automatic", "matched", "F_fixed", "random_fixed", "full")
COUNTS = {"development": 426, "additional": 24}


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
        raise RuntimeError("Replay requires local data. Network access disabled.")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_release():
    with RELEASE.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r["study"], int(r["case_id"]), r["arm"]): r for r in rows}
    expected = {
        (study, i, arm) for study, n in COUNTS.items() for i in range(n) for arm in ARMS
    }
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError("Missing, duplicate or unexpected released case/arm")
    return indexed


def selections(case):
    """No width or score is supplied by the reference CSV."""
    settings = dict(task=case.task, seed=case.seed)
    peer = chosen(case.selection_X(), case.y, **settings)[0]
    k = len(peer)
    yield "peer", peer
    yield "automatic", select_marginal(case.selection_X(), case.y, **settings)[0]
    yield "matched", select_marginal(case.selection_X(), case.y, width=k, **settings)[0]
    yield "F_fixed", case.select_F(k)
    yield "random_fixed", case.select_random(k)
    yield "full", np.arange(case.X.shape[1])


def replay(study, cases, reference):
    counts = dict.fromkeys(ARMS, 0)
    decisions = 0
    for count, (case, i, panel) in enumerate(cases, 1):
        p = case.X.shape[1]
        meta = dict(
            panel=panel,
            dataset=case.key[1],
            fold=case.key[2],
            seed=case.seed,
            p=p,
            n_train=len(case.y),
            n_test=len(case.truth),
            **dict(zip(panels.HASHES, panels.input_hashes(case), strict=True)),
        )
        for arm, cols in selections(case):
            key = (study, i, arm)
            row = reference.pop(key)
            if (
                not len(cols)
                or not np.array_equal(np.unique(cols), cols)
                or not 0 <= cols[0] <= cols[-1] < p
            ):
                raise ValueError(f"{key}: invalid selected indices")
            if arm == "peer":
                width = len(cols)
            elif arm in ("matched", "F_fixed", "random_fixed") and len(cols) != width:
                raise ValueError(f"{key}: expected width {width}")
            pred, decision = case.predict(cols)
            score = float(case.score(pred, decision))
            observed = dict(
                **meta,
                k=len(cols),
                cols_sha=panels.bench.digest(cols),
                pred_sha=panels.bench.digest(pred),
                decision_sha="" if decision is None else panels.bench.digest(decision),
            )
            errors = [
                field for field, value in observed.items() if str(value) != row[field]
            ]
            if not np.isfinite(score) or score != float(row["score"]):
                errors.append("score")
            if errors:
                raise ValueError(f"{key}: mismatches in {errors}")
            counts[arm] += 1
            decisions += int(decision is not None)
        if count % 50 == 0 or count == COUNTS[study]:
            print(f"{study}: {count}/{COUNTS[study]} cases verified", flush=True)
    if set(counts.values()) != {COUNTS[study]}:
        raise ValueError(f"{study}: incomplete replay")
    rows = sum(counts.values())
    return dict(
        cases=COUNTS[study],
        rows_by_arm=counts,
        input_hash_fields=rows * len(panels.HASHES),
        column_hashes=rows,
        prediction_hashes=rows,
        decision_hashes=decisions,
        absent_decisions=rows - decisions,
        exact_scores=rows,
        exact_widths=rows,
    )


def main():
    sys.addaudithook(offline)
    start = perf_counter()
    release_sha = checksum(RELEASE)
    reference = read_release()
    with threadpool_limits(limits=1):
        if any(info["num_threads"] != 1 for info in threadpool_info()):
            raise RuntimeError("Expected a single numerical thread")
        dev = replay(
            "development", inputs(set(range(COUNTS["development"]))), reference
        )
        aux = replay(
            "additional",
            ((case, j, "confirmation") for j, case in enumerate(additional())),
            reference,
        )
        if reference or checksum(RELEASE) != release_sha:
            raise ValueError("Incomplete replay or changed release")
        if any(info["num_threads"] != 1 for info in threadpool_info()):
            raise RuntimeError("Unexpected thread count after replay")
    receipt = dict(
        status="passed",
        scope="One selection and prediction per arm. No benchmark timings remeasured.",
        command=r".\thesis-python.ps1 -m research.final_check.replay_predictions",
        numerical_threads=1,
        release=RELEASE.relative_to(ROOT).as_posix(),
        release_sha256=release_sha,
        replay_sha256=checksum(Path(__file__)),
        selector_library_sha256=checksum(Path(prepare()._name)),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
        ),
        development=dev,
        additional=aux,
        verification_seconds=round(perf_counter() - start, 3),
    )
    (HERE / "replay_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
