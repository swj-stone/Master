"""Rebuild the main comparisons and figures from reversed schedules."""

import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ("peer", "previous", "matched", "automatic", "F_fixed", "random_fixed", "full")
HASHES = ["train_sha", "target_sha", "test_sha", "truth_sha"]
EPS = 1.0e-12
METRICS = {"r2": "R2", "balanced_accuracy": "BA"}


def frames(path):
    record = json.loads((path / "protocol.json").read_text())
    for name, digest in record["digests"].items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed table {name}")
    paired = pd.read_csv(
        path / "paired.csv", keep_default_na=False, float_precision="round_trip"
    )
    clocks = pd.read_csv(path / "clocks.csv.gz", float_precision="round_trip")
    n = paired.case_id.nunique()
    assert (
        len(paired) == n * len(ARMS)
        and len(clocks) == record["rows"] == len(paired) * 6
    )
    assert set(paired.arm) == set(ARMS)
    assert not paired.duplicated(["case_id", "arm"]).any()
    assert 0 < n and paired.case_id.min() == 0 and paired.case_id.max() == n - 1
    assert (
        len(
            paired[
                ["case_id", "dataset", "metric", "p", "n_train", *HASHES]
            ].drop_duplicates()
        )
        == n
    )
    assert (
        clocks.total_ms.gt(0).all()
        and clocks.select_ms.between(0, clocks.total_ms).all()
    )
    assert np.isfinite(paired.score).all() and paired.k.between(1, paired.p).all()
    assert clocks.repeat.isin(range(3)).all() and clocks.process.isin([1, 2]).all()
    assert clocks.position.between(0, len(ARMS) - 1).all()
    assert not clocks.duplicated(["case_id", "process", "repeat", "position"]).any()
    order = clocks.pivot(
        index=["case_id", "arm"], columns=["process", "repeat"], values="position"
    )
    for rep in range(3):
        assert ((order[1, 0] + rep * len(ARMS) // 3) % len(ARMS) == order[1, rep]).all()
        assert (order[1, rep] + order[2, rep] == len(ARMS) - 1).all()
    for col in ("select_ms", "total_ms"):
        mid = (
            clocks.pivot(
                index=["case_id", "arm", "process"], columns="repeat", values=col
            )
            .median(axis=1)
            .unstack()
        )
        b = paired.set_index(["case_id", "arm"]).sort_index()
        np.testing.assert_array_equal(b[[col + "1", col + "2"]].values, mid.values)
        paired[col] = (paired[col + "1"] + paired[col + "2"]) / 2.0
    paired["metric"] = paired.metric.replace(METRICS)
    data = {
        key: paired[paired.arm == key].set_index("case_id").sort_index() for key in ARMS
    }
    full = data["full"]
    for arm, row in data.items():
        if arm in ["matched", "F_fixed", "random_fixed"]:
            assert row.k.equals(data["peer"].k)
        row["retained"] = row.k / row.p
        row["loss"] = full.score - row.score
        row["reduced"] = row.k < row.p
        row["safe"] = row.reduced & (row.loss <= 0.02 + EPS)
        row["fast"] = faster(row, full)
        row["joint"] = row.fast & row.safe
        row["strict"] = row.safe & faster(row, full, 0.9)
    return data


def faster(a, b, factor=1.0):
    return (a.total_ms1 < factor * b.total_ms1) & (a.total_ms2 < factor * b.total_ms2)


def masks(a, aux):
    groups = {
        "all": a.p > 0,
        "small": a.p <= 32,
        "large": a.p > 32,
        "wide": a.p > 2048,
        "tall": a.n_train >= 5000,
        "regression": a.task == "regression",
        "classification": a.task != "regression",
        "first_input": ~a.duplicated(HASHES),
        "omit_isolet": a.dataset != "isolet",
        "omit_top_two": ~a.dataset.isin(["isolet", "gisette"]),
    }
    groups.update({f"metric/{key}": a.metric == key for key in a.metric.unique()})
    groups.update({f"dataset/{key}": a.dataset == key for key in a.dataset.unique()})
    if not aux:
        labels = pd.read_csv(
            HERE.parent / "loopgt/closing/evidence/source-cases.csv",
            keep_default_na=False,
        ).set_index("case_id")
        assert a.dataset.equals(labels.dataset)
        groups.update(
            {f"source/{key}": labels.source == key for key in labels.source.unique()}
        )
        groups.update({"core": a.index < 405, "supplement": a.index >= 405})
    return groups


def counts(data, group, mask):
    ref = data["peer"].loc[mask]
    for key, d in data.items():
        b = d.loc[mask]
        diff = ref.score - b.score
        row = dict(
            group=group,
            arm=key,
            n=len(b),
            inputs=len(b.drop_duplicates(HASHES)),
            names=b.dataset.nunique(),
            k_share=b.retained.median(),
            sum_k=b.k.sum(),
            sum_selection=b.select_ms.sum(),
            sum_ms=b.total_ms.sum(),
            median_ms=b.total_ms.median(),
            median_ratio_full=(
                b.total_ms / data["full"].loc[mask, "total_ms"]
            ).median(),
            score=b.score.mean() if b.metric.nunique() == 1 else np.nan,
            wins=(diff > EPS).sum(),
            ties=(abs(diff) <= EPS).sum(),
            losses=(diff < -EPS).sum(),
            big_gain=(diff >= 0.02 - EPS).sum(),
            big_loss=(diff <= -0.02 + EPS).sum(),
            same_k=(ref.k == b.k).sum(),
            same_set=(ref.cols_sha == b.cols_sha).sum(),
            faster=faster(ref, b).sum(),
            slower=faster(b, ref).sum(),
            paired_median=(ref.total_ms / b.total_ms).median(),
            gain_joint=(ref.joint & ~b.joint).sum(),
            lost_joint=(b.joint & ~ref.joint).sum(),
            higher_faster=((diff > EPS) & faster(ref, b)).sum(),
        )
        for col in ("reduced", "safe", "fast", "joint", "strict"):
            row[col] = int(b[col].sum())
        yield row


def summaries(path, aux):
    data = frames(path)
    a = data["peer"]
    groups = masks(a, aux)
    table = pd.DataFrame(
        row
        for key, mask in groups.items()
        if np.any(mask)
        for row in counts(data, key, mask)
    )
    table.to_csv(path / "comparisons.csv", index=False)
    fields = [
        "arm",
        "n",
        "sum_k",
        "k_share",
        "sum_selection",
        "sum_ms",
        "reduced",
        "safe",
        "joint",
        "strict",
        "wins",
        "ties",
        "losses",
        "faster",
        "slower",
    ]
    print(table[table.group == "all"][fields].round(4).to_string(index=False))
    print(
        table[table.group.str.startswith("metric/")]
        .pivot(index="group", columns="arm", values="score")
        .round(5)
        .to_string()
    )
    # Resample dataset names with replacement. Repeated splits remain in one cluster.
    rng = np.random.default_rng(129214)
    result = []
    for tag in ["all", "tall", "wide", "regression", "classification"]:
        mask = groups[tag]
        if not np.any(mask):
            continue
        a = data["peer"].loc[mask]
        for key in ["previous", "matched", "automatic", "F_fixed", "random_fixed"]:
            b = data[key].loc[mask]
            vals = pd.DataFrame(
                {
                    "joint": a.joint.astype(int) - b.joint.astype(int),
                    "safe": a.safe.astype(int) - b.safe.astype(int),
                    "strict": a.strict.astype(int) - b.strict.astype(int),
                    "log_ratio": np.log(a.total_ms / b.total_ms),
                    "score_direction": (a.score > b.score + EPS).astype(int)
                    - (b.score > a.score + EPS).astype(int),
                }
            )
            v = vals.groupby(a.dataset).mean()
            idx = rng.integers(len(v), size=(10000, len(v)))
            for name in v.columns:
                sample = v[name].to_numpy()
                lo, hi = np.quantile(sample[idx].mean(axis=1), [0.025, 0.975])
                result.append(
                    dict(
                        group=tag,
                        arm=key,
                        statistic=name,
                        n_names=len(v),
                        mean=sample.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(result).to_csv(path / "cluster.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--aux", action="store_true")
    args = p.parse_args()
    summaries(args.path, args.aux)
