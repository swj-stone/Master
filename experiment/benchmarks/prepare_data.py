"""Prepare the ten CSV snapshots used by the benchmark protocol."""

from __future__ import annotations

from hashlib import file_digest
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
import yaml

from experiment.benchmarks.protocol import RAW_SIX, STATSMODELS_FOUR
from experiment.paths import ROOT


def _gisette_frame() -> pd.DataFrame:
    """Recreate the registered scaled, shuffled rows from UCI's two labelled splits."""
    url = "https://archive.ics.uci.edu/static/public/170/gisette.zip"
    with urlopen(url, timeout=120) as response, ZipFile(BytesIO(response.read())) as archive:
        def read(member: str) -> np.ndarray:
            with archive.open(member) as stream:
                return np.loadtxt(stream, dtype=np.int16)

        train = read("GISETTE/gisette_train.data")
        valid = read("GISETTE/gisette_valid.data")
        labels = np.concatenate(
            [read("GISETTE/gisette_train.labels"), read("gisette_valid.labels")]
        )

    # Scale by the training maxima. Columns absent in training stay zero there
    # and use their own validation maximum if they appear in that split.
    train_max = train.max(axis=0)
    valid_max = np.where(train_max > 0, train_max, valid.max(axis=0))
    # The snapshot uses LIBSVM's six significant digits, then six decimal
    # places rounded half away from zero. Tabulate once per distinct maximum.
    scale = np.zeros((1000, 1000))
    for maximum in np.unique(valid_max[valid_max > 0]):
        values = 2 * np.arange(1000) / maximum - 1
        rounded = np.array([float(f"{value:.6g}") for value in values])
        scale[maximum] = np.sign(rounded) * np.floor(np.abs(rounded) * 1e6 + 0.5) / 1e6

    order = np.random.default_rng(42).permutation(len(labels))
    limits = np.where(order[:, None] < len(train), train_max, valid_max)
    values = scale[limits, np.vstack([train, valid])[order]]
    df = pd.DataFrame(values, columns=[f"f{i}" for i in range(1, values.shape[1] + 1)])
    df["label"] = (labels[order] > 0).astype(int)
    return df


def _raw_frame(name: str) -> pd.DataFrame:
    """Recreate the registered column order, target encoding and numeric types."""
    if name == "abalone":
        return pd.read_csv(
            "https://raw.githubusercontent.com/Vector-s-Lab/LinearRegression/main/"
            "data/abalone_processing.csv"
        )
    if name == "spambase":
        words = (
            "make address all 3d our over remove internet order mail receive will "
            "people report addresses free business email you credit your font 000 "
            "money hp hpl george 650 lab labs telnet 857 data 415 85 technology "
            "1999 parts pm direct cs meeting original project re edu table conference"
        )
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data",
            header=None,
        )
        df.columns = (
            [f"word_freq_{word}" for word in words.split()]
            + [f"char_freq_{char}" for char in ";([!$#"]
            + [f"capital_run_length_{stat}" for stat in ("average", "longest", "total")]
            + ["is_spam"]
        )
        return df

    if name == "credit_card_fraud":
        data = fetch_openml(data_id=1597, as_frame=True, parser="auto", cache=False)
        df = data.frame.drop(columns="Class")
        df.columns = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df["Class"] = data.frame["Class"].astype(int)
        return df
    if name == "gisette":
        return _gisette_frame()
    if name == "madelon":
        data = fetch_openml(data_id=1485, as_frame=True, parser="auto", cache=False)
    elif name == "isolet":
        data = fetch_openml(name=name, version=1, as_frame=True, parser="auto", cache=False)
    else:
        raise ValueError(f"Unknown raw dataset: {name}")
    df = data.data.astype(float)
    df.columns = [f"f{i}" for i in range(1, df.shape[1] + 1)]
    labels = sorted(data.target.unique())
    target = data.target.map({label: i for i, label in enumerate(labels)})
    target.name = "letter" if name == "isolet" else "label"
    return pd.concat([df, target], axis=1)


def _verify(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular CSV at {path}")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def _publish(source: Path, destination: Path) -> None:
    """Copy across filesystems without overwriting an existing snapshot."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream:
        output = destination.open("xb")
        try:
            with output:
                copyfileobj(stream, output)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def prepare_data(root: Path = ROOT) -> None:
    """Check all existing files, then publish each new CSV once its digest matches."""
    snapshots = {}
    for name in RAW_SIX:
        config = root / "configs" / f"{name}.yaml"
        spec = yaml.safe_load(config.read_text(encoding="utf-8"))["dataset"]
        path = Path(spec["raw_path"])
        if path != Path("data/raw") / f"{name}.csv":
            raise ValueError(f"Unexpected CSV path in {config}: {path}")
        snapshots[name] = (root / path, spec["raw_sha256"])
    for name, (_, digest) in STATSMODELS_FOUR.items():
        path = root / "data/statsmodels/datasets" / name / f"{name}.csv"
        snapshots[name] = (path, digest)

    missing = {}
    for name, (path, digest) in snapshots.items():
        if path.exists() or path.is_symlink():
            _verify(path, digest)
        else:
            missing[name] = (path, digest)

    if missing:
        (root / "tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=root / "tmp") as work:
            for name, (path, digest) in missing.items():
                print(f"Preparing {name}", flush=True)
                staged = Path(work) / path.name
                if name in RAW_SIX:
                    _raw_frame(name).to_csv(staged, index=False, lineterminator="\r\n")
                else:
                    raw = files("statsmodels").joinpath("datasets", name, path.name).read_bytes()
                    staged.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
                _verify(staged, digest)
                _publish(staged, path)
                staged.unlink()
    print(f"Verified {len(snapshots)} CSVs ({len(missing)} created).")


if __name__ == "__main__":
    prepare_data()
