"""Seven additional sources. No selector development uses these outcomes."""

from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, load_iris
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from research.wide_blocks.panels import Case, prior

RAW = Path(__file__).resolve().parents[2] / "data/raw/final-check"
SEEDS = (1129, 2027, 4099)
UCI = {
    "ionosphere": (
        "52/ionosphere",
        "4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860",
    ),
    "sonar": (
        "151/connectionist+bench+sonar+mines+vs+rocks",
        "088b0b6813fb5ab84736bc2a1e3d6bb886e317520d2f2c04152e2ed65af7a18d",
    ),
    "landsat": (
        "146/statlog+landsat+satellite",
        "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c",
    ),
    "spectf": (
        "96/spectf+heart",
        "24409e8bd112d372ec993304f029d61e5d2daa2de091399e2c3f84eed4f021ce",
    ),
    "music": (
        "315/geographical+original+of+music",
        "37bd14730ef7e4786e094421982ad32536298a9d84d875cd35d27423f14b409a",
    ),
}


def read(name, member, sep=","):
    path = RAW / (name + ".zip")
    if sha256(path.read_bytes()).hexdigest() != UCI[name][1]:
        raise ValueError(f"Changed source file {path}")
    with ZipFile(path) as z:
        return pd.read_csv(BytesIO(z.read(member)), header=None, sep=sep)


def evaluate(truth, metric, pred, decision):
    if metric == "BA":
        return balanced_accuracy_score(truth, pred)
    return r2_score(truth, pred)


def task_cases(name, x, y, regression=False, fixed=None):
    task = "regression" if regression else "classification"
    metric = "R2" if regression else "BA"
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    assert x.ndim == 2 and len(x) == len(y) and np.isfinite(x).all()
    for seed in SEEDS:
        if fixed is None:
            split = train_test_split(
                np.arange(len(y)),
                test_size=0.25,
                random_state=seed,
                stratify=None if regression else y,
            )
        else:
            split = np.arange(fixed), np.arange(fixed, len(y))
        train, test = split
        assert not np.intersect1d(train, test).size
        X, target, Xt, truth = x[train], y[train], x[test], y[test]
        yield Case(
            ("additional", name, "official" if fixed else "holdout", seed),
            X,
            target,
            Xt,
            truth,
            task,
            metric,
            Path(__file__),
            "",
            partial(prior.restricted_train, X, target, Xt, task, seed, False),
            partial(evaluate, truth, metric),
        )


def cases():
    yield from task_cases("iris", *load_iris(return_X_y=True))
    yield from task_cases(
        "california_housing",
        *fetch_california_housing(download_if_missing=False, return_X_y=True),
        regression=True,
    )
    for name, member in [
        ("ionosphere", "ionosphere.data"),
        ("sonar", "sonar.all-data"),
    ]:
        t = read(name, member)
        y = np.unique(t.iloc[:, -1], return_inverse=True)[1]
        yield from task_cases(name, t.iloc[:, :-1], y)
    for name, train, test, label, sep in [
        ("landsat", "sat.trn", "sat.tst", -1, r"\s+"),
        ("spectf", "SPECTF.train", "SPECTF.test", 0, ","),
    ]:
        a = read(name, train, sep)
        b = read(name, test, sep)
        t = pd.concat([a, b], ignore_index=True)
        y = t.pop(t.columns[label])
        yield from task_cases(name, t, y, fixed=len(a))
    t = read("music", "Geographical Original of Music/default_features_1059_tracks.txt")
    assert t.shape == (1059, 70)
    for name, pos in [("latitude", -2), ("longitude", -1)]:
        yield from task_cases(
            "music_" + name,
            t.iloc[:, :-2],
            t.iloc[:, pos],
            regression=True,
        )


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (slug, digest) in UCI.items():
        path = RAW / (name + ".zip")
        if not path.exists():
            with urlopen(
                "https://archive.ics.uci.edu/static/public/" + slug + ".zip", timeout=60
            ) as f:
                data = f.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            path.write_bytes(data)
    fetch_california_housing()
    for c in cases():
        print(c.key, c.X.shape, c.Xt.shape)
