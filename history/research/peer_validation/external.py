"""Three source-disjoint UCI holdouts. Freeze the design before the timed runs."""
import argparse
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info, threadpool_limits

from research.fast_single.selector import select_fast
from research.peer_validation import benchmark as protocol
from research.peer_validation import report
from research.wide_blocks import panels


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/raw/peer-validation-holdout"
EVIDENCE = HERE / "evidence-holdout"
SEEDS = (1129, 2027, 3469)
SOURCES = {
    "musk2": ("musk.csv", "https://archive.ics.uci.edu/static/public/75/data.csv",
              "029e743e24b4e58f35338021def28e12da9b0aeb866bbf86751b7b0d58f5232e",
              "10.24432/C51608"),
    "dry_bean": ("bean.zip", "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip",
                 "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f",
                 "10.24432/C50S4B"),
    "uji_longitude": ("uji.zip", "https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip",
                      "893512b82dfd7a7c345d84195b1c8019fbca0fa0d7820ce491ce5aa45ec3782f",
                      "10.24432/C5MS59"),
}


def design():
    return {
        "sources": {name: dict(zip(("file", "download", "sha256", "doi"), spec))
                    for name, spec in SOURCES.items()},
        "seeds": SEEDS, "timed_arms": protocol.GROUPS,
        "musk2": "166 conformation features. Stratified 75/25 molecule split. Train on "
                 "conformations. In the timed region pool test decisions by molecule maximum "
                 "and threshold at zero. Score balanced accuracy with equal weight per molecule within class.",
        "dry_bean": "16 numeric features. 75/25 split of distinct feature vectors, stratified "
                    "by class (group majority, smallest encoded class on ties). All original rows "
                    "stay in their group's fold. Score balanced accuracy on held-out rows.",
        "uji_longitude": "Official training/validation files. WAP001..WAP520 only; replace "
                         "the undetected sentinel 100 with -110. Predict LONGITUDE, scored by R2. "
                         "Seeds change selector sampling only. Official row order is preserved.",
        "predictor": "All arms use the main benchmark's standardized LSQR ridge classifier or "
                     "ridge regressor and its pinned penalty, tolerance and iteration limit.",
        "clock": "Supplied widths determined from training features and labels before timing. "
                 "Two sequential independent processes, per-method warmup and three rotated "
                 "timed repetitions each; reversed order in the second process. Include selection, "
                 "slicing, preprocessing, fitting and batch prediction; scoring outside timer.",
        "development_registry": "Checked the original 405 sources and the 4 previous transfer sources. "
                                "UCI Multiple Features was already present and was excluded before evaluating any new scores.",
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def verify_sources(fetch=False):
    DATA.mkdir(parents=True, exist_ok=True)
    for filename, url, expected, _ in SOURCES.values():
        local = DATA / filename
        if not local.is_file() and fetch:
            with urlopen(url, timeout=90) as stream:
                blob = stream.read()
            if sha256(blob).hexdigest() != expected:
                raise ValueError(f"UCI source changed: {url}")
            local.write_bytes(blob)
        if sha256(local.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data file {local}")


def split_groups(groups, y, seed):
    values, inv = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(values), int(y.max()) + 1), dtype=int)
    np.add.at(counts, (inv, y), 1)
    group_train, group_test = train_test_split(np.arange(len(values)), test_size=.25,
                                               random_state=seed, stratify=counts.argmax(axis=1))
    rng = np.random.default_rng(seed)
    train = rng.permutation(np.flatnonzero(np.isin(inv, group_train)))
    test = rng.permutation(np.flatnonzero(np.isin(inv, group_test)))
    assert not np.intersect1d(inv[train], inv[test]).size
    assert np.array_equal(np.sort(np.r_[train, test]), np.arange(len(y)))
    sizes = counts.sum(axis=1)
    stats = {"groups_train": len(group_train), "groups_test": len(group_test),
             "repeated_groups": int((sizes > 1).sum()), "rows_beyond_first_group_member": int((sizes - 1).sum()),
             "conflicting_group_labels": int(np.sum(np.sum(counts > 0, axis=1) > 1)),
             "groups_crossing_split": 0}
    return train, test, stats


def molecule_predict(X, y, Xt, seed, test_group, cols):
    _, decisions = panels.prior.restricted_train(X, y, Xt, "classification", seed, False, cols)
    pooled = np.full(int(test_group.max()) + 1, -np.inf)
    np.maximum.at(pooled, test_group, decisions)
    return (pooled > 0).astype(np.int64), pooled


def score_labels(truth, predictions, decisions, *, regression):
    return float(r2_score(truth, predictions) if regression else balanced_accuracy_score(truth, predictions))


def cases():
    for dataset, (filename, _, _, _) in SOURCES.items():
        path = DATA / filename
        if dataset == "musk2":
            frame = pd.read_csv(path)
            fields = [f"f{i}" for i in range(1, 167)]
            X = frame[fields].to_numpy(dtype=float)
            y = frame["class"].to_numpy(dtype=np.int64)
            groups = frame["molecule_name"].to_numpy(dtype=str)
            assert X.shape == (6598, 166) and len(np.unique(groups)) == 102
        elif dataset == "dry_bean":
            with ZipFile(path) as archive:
                text = archive.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode("utf8")
            marker = text.lower().index("@data") + len("@data")
            frame = pd.read_csv(BytesIO(text[marker:].encode()), header=None, float_precision="round_trip")
            X = frame.iloc[:, :-1].to_numpy(dtype=float)
            labels, y = np.unique(frame.iloc[:, -1].astype(str), return_inverse=True)
            _, groups = np.unique(X, axis=0, return_inverse=True)
            assert X.shape == (13611, 16) and len(labels) == 7
        else:
            features = [f"WAP{i:03d}" for i in range(1, 521)]
            fields = features + ["LONGITUDE"]
            with ZipFile(path) as archive:
                frames = [pd.read_csv(archive.open(f"UJIndoorLoc/{key}Data.csv"), usecols=fields)
                          for key in ("training", "validation")]
            X, Xt = (f[features].to_numpy(dtype=float, copy=True) for f in frames)
            # The raw WAPs are integers in [-104, 100]. Comparing row bytes
            # checks exact overlaps without constructing a 520-level index.
            training_fingerprints = {row.tobytes() for row in np.ascontiguousarray(X, dtype=np.int16)}
            matching_test = sum(row.tobytes() in training_fingerprints for row in np.ascontiguousarray(Xt, dtype=np.int16))
            split_summary = {"official_split": True, "test_rows_with_exact_train_fingerprint": matching_test,
                             "undetected_fraction_train": float(np.mean(X == 100)),
                             "undetected_fraction_test": float(np.mean(Xt == 100))}
            X[X == 100], Xt[Xt == 100] = -110., -110.
            y, yt = (f["LONGITUDE"].to_numpy(dtype=float) for f in frames)
            del training_fingerprints, frames
            assert X.shape == (19937, 520) and Xt.shape == (1111, 520)

        values = (X, y, Xt, yt) if dataset == "uji_longitude" else (X, y)
        if not all(np.isfinite(a).all() for a in values):
            raise ValueError(f"Nonfinite input in {dataset}")

        for seed in SEEDS:
            regression = dataset == "uji_longitude"
            task = "regression" if regression else "classification"
            metric = {"musk2": "molecule_balanced_accuracy", "dry_bean": "balanced_accuracy",
                      "uji_longitude": "r2"}[dataset]
            if regression:
                x_train, y_train, x_test, truth = X, y, Xt, yt
                split_info = split_summary
            else:
                train, test, split_info = split_groups(groups, y, seed)
                x_train, y_train, x_test, truth = X[train], y[train], X[test], y[test]
                split_info.update(train_rows_sha256=panels.bench.digest(train),
                                  test_rows_sha256=panels.bench.digest(test))
            if dataset == "musk2":
                unique_test, first, group = np.unique(groups[test], return_index=True, return_inverse=True)
                assert np.array_equal(truth, truth[first][group])
                assert len(unique_test) == split_info["groups_test"]
                truth = truth[first]
                predict = partial(molecule_predict, x_train, y_train, x_test, seed, group)
                split_info["test_row_to_molecule_sha256"] = panels.bench.digest(group)
            else:
                predict = partial(panels.prior.restricted_train, x_train, y_train, x_test,
                                  task, seed, False)
            case = panels.Case(("new_holdout", dataset, 0, seed), x_train, y_train, x_test,
                               truth, task, metric, path, "", predict,
                               partial(score_labels, truth, regression=regression))
            meta = dict(n_train_rows=len(y_train), n_test_rows=len(x_test), scored_units=len(truth),
                        p=x_train.shape[1], metric=metric, **split_info,
                        **dict(zip(panels.HASHES, panels.input_hashes(case))))
            yield case, meta


def reference(case, meta, case_id):
    row = dict(meta, case_id=case_id, task={"musk2": "binary", "dry_bean": "multiclass",
                                           "uji_longitude": "regression"}[case.key[1]])
    for arm in ("fast", "full", "F_fast", "random_fast"):
        if arm == "fast":
            arrays, _, _ = protocol.clock.deploy(case, "single", None, select_fast)
            width = len(arrays[0])
        else:
            arrays, _, _ = protocol.clock.deploy(case, arm, width if arm != "full" else None, None)
        cols, preds, decisions = arrays
        values = (len(cols), case.score(preds, decisions),
                  *(panels.bench.digest(a) if a is not None else "" for a in arrays))
        row.update({f"{f}_{arm}": v for f, v in zip(protocol.QUALITY, values)})
    return row


def run(base, proc):
    verify_sources()
    expected = json.dumps(design(), sort_keys=True)
    if json.dumps(json.loads((EVIDENCE / "design.json").read_text(encoding="utf8")), sort_keys=True) != expected:
        raise ValueError("Design differs from the pre-run protocol")
    manifest = protocol.protocol()
    manifest.update(design=design(), script_sha256=panels.bench.checksum(Path(__file__)))
    base.mkdir(parents=True, exist_ok=True)
    manifest_path = base / "protocol.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf8")) != json.loads(json.dumps(manifest)):
            raise ValueError("Changed source, executable or design. Use a new run directory.")
    elif proc == 1:
        write_json(manifest_path, manifest)
    else:
        raise ValueError("First timing process required")
    folder = base / f"pass{proc}"
    folder.mkdir(exist_ok=True)
    trace = {"pid": os.getpid(), "process": proc, "started": protocol.now(),
             "executable": sys.executable, "threads": threadpool_info()}
    if any(item["num_threads"] != 1 for item in trace["threads"]):
        raise ValueError("Single-threaded numerical libraries required")
    receipt = folder / f"process-{os.getpid()}.json"
    write_json(receipt, trace)
    measured = []
    for case_id, (case, meta) in enumerate(cases(), 417):
        name = f"case-{case_id:03d}"
        split_path = base / f"{name}-input.json"
        split = dict(meta, key=case.key)
        if split_path.exists():
            if json.loads(split_path.read_text(encoding="utf8")) != json.loads(json.dumps(split)):
                raise ValueError(f"Changed holdout inputs at {case.key}")
        elif proc == 1:
            write_json(split_path, split)
        else:
            raise ValueError("Missing first process split")
        if (folder / f"{name}.csv").is_file():
            continue
        # These independent training-only budget and warm-up predictions are
        # outside the timers. Every timed invocation is verified against them.
        row = reference(case, meta, case_id)
        protocol.measure(case, row, "new_holdout", pd.DataFrame(), proc, folder)
        measured.append(case_id)
        print(f"{protocol.now()} pass {proc} completed {case.key}", flush=True)
    trace.update(finished=protocol.now(), measured=measured)
    write_json(receipt, trace)


def summarize(base):
    raw = pd.concat([protocol.read_csv(base / f"pass{proc}/case-{i:03d}.csv")
                     for proc in (1, 2) for i in range(417, 426)], ignore_index=True)
    key = ["case_id", "arm"]
    if raw.duplicated(key + ["process", "repeat"]).any() or len(raw) != 9 * len(protocol.GROUPS) * 6:
        raise ValueError("Incorrect coverage of independent timings")
    if not raw.groupby(key).size().eq(6).all() or set(raw.arm) != set(protocol.GROUPS):
        raise ValueError("Incorrect coverage of methods")
    constants = raw[[*protocol.META, "arm", *protocol.QUALITY]].drop_duplicates()
    if constants.duplicated(key).any():
        raise ValueError("Predictions, features or scores differ")
    medians = raw.groupby(key + ["process"])[["select_ms", "total_ms"]].median().unstack()
    medians.columns = [f"{name}{int(proc)}" for name, proc in medians.columns]
    paired = constants.merge(medians, on=key, validate="one_to_one").sort_values(key)
    paired.to_csv(EVIDENCE / "paired.csv", index=False)
    raw[[*key, "timed_arm", "process", "repeat", "position", "select_ms", "total_ms"]].to_csv(
        EVIDENCE / "raw-timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    provenance = json.loads((base / "protocol.json").read_text(encoding="utf8"))
    provenance.update(splits=[json.loads(p.read_text(encoding="utf8")) for p in sorted(base.glob("case-*-input.json"))],
                      processes=[json.loads(p.read_text(encoding="utf8")) for p in sorted(base.glob("pass*/process-*.json"))],
                      paired_sha256=panels.bench.checksum(EVIDENCE / "paired.csv"),
                      raw_sha256=panels.bench.checksum(EVIDENCE / "raw-timings.csv.gz"))
    write_json(EVIDENCE / "protocol.json", provenance)
    arms = {a: d.set_index('case_id') for a, d in paired.groupby('arm')}
    full = arms['full']
    comparisons = [(a, b) for a, b in report.PAIRS if a in arms and b in arms]
    comparisons.extend((a, 'full') for a in arms if a != 'full')
    scopes = [('new_holdout', full.index), *[(name, d.index) for name, d in full.groupby('dataset')]]
    records = [dict(scope=scope, method=a, comparator=b,
                    **report.compare(arms[a].loc[ids], arms[b].loc[ids], full.loc[ids]))
               for scope, ids in scopes for a, b in comparisons]
    pd.DataFrame(records).to_csv(EVIDENCE / 'comparison.csv', index=False)
    print(f"Verified {len(paired)} case-method pairs and {len(raw)} paired readings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE.parents[1] / "results/minpi-study/peer-validation-holdout-20261205c")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--prepare", action="store_true")
    command.add_argument("--process", choices=(1, 2), type=int)
    command.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        verify_sources(fetch=True)
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        design_file = EVIDENCE / "design.json"
        if design_file.exists() and json.loads(design_file.read_text(encoding="utf8")) != json.loads(json.dumps(design())):
            raise ValueError("Pre-run design differs from existing record")
        write_json(design_file, design())
    elif args.summarize:
        summarize(args.base)
    else:
        with threadpool_limits(1):
            run(args.base, args.process)
