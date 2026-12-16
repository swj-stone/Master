"""Regenerate the 64 simulation inputs and evaluate equation (8) without fitting."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
V = 1.0 + 0.35**2


def oracle(fraction, metric):
    """Population score with all relevant coefficients known."""
    squared = np.asarray(fraction) / V
    if metric == "R2":
        return squared
    if metric == "BA":
        return 1 - np.arccos(np.sqrt(squared)) / np.pi
    raise ValueError(metric)


def panel(row):
    """Reproduce the original Gaussian designs from the stored identifiers."""
    parts = row.dataset.split("_")
    assert len(parts) == 4 and parts[0] == "sim"
    shape = {64: 0, 256: 1}[row.p]
    n, p = row.n_train, row.p
    assert n == (2048, 4096)[shape] and row.n_test == 1024
    replicate = row.seed - 64063
    assert 1 <= replicate <= 8
    diffuse = {"proxy": 0, "diffuse": 1}[parts[1]]
    binary = {"regression": 0, "classification": 1}[parts[2]]
    assert parts[3] == f"p{p}" and row.metric == ("R2", "BA")[binary]
    rng = np.random.default_rng([2026111807, shape, replicate, diffuse, binary])
    count = n + 1024
    x = rng.standard_normal((count, p))
    if diffuse:
        signs = rng.choice([-1, 1], p)
        y = x @ (signs / np.sqrt(p))
    else:
        latent = rng.standard_normal((count, 8))
        beta = rng.uniform(0.7, 1.3, 8) * rng.choice([-1, 1], 8)
        beta /= np.linalg.norm(beta)
        x[:, :32] = np.repeat(latent, 4, axis=1) + 0.15 * x[:, :32]
        y = latent @ beta
    y += 0.35 * rng.standard_normal(count)
    if binary:
        y = (y > 0).astype(int)
    x = np.ascontiguousarray(x[:, rng.permutation(p)])
    return x[:n], y[:n], x[n:], y[n:]


def check():
    frame = pd.read_csv(
        ROOT / "results.csv", keep_default_na=False, float_precision="round_trip"
    )
    frame = frame[frame.dataset.str.startswith("sim_") & (frame.study == "development")]
    peer = frame[frame.arm == "peer"]
    assert len(peer) == 64 and peer.fast.all()
    assert peer.groupby("dataset").seed.nunique().eq(8).all()
    with threadpool_limits(limits=1):
        for row in peer.itertuples():
            x, y, xt, truth = panel(row)
            for name, array, expected in zip(
                ["train", "target", "test", "truth"],
                [x, y, xt, truth],
                [row.train_sha, row.target_sha, row.test_sha, row.truth_sha],
            ):
                digest = sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
                if digest != expected:
                    raise ValueError(
                        (row.case_id, row.dataset, row.seed, name, digest, expected)
                    )
    print("All 256 array digests match the recorded inputs.")
    grouped = (
        frame.groupby([frame.dataset.str.split("_").str[1], "arm"])
        .joint.sum()
        .unstack()
    )
    assert (grouped.loc["diffuse"] == 0).all()
    assert grouped.loc[
        "proxy", ["peer", "automatic", "matched", "F_fixed", "random_fixed"]
    ].tolist() == [32, 29, 32, 32, 11]
    print(grouped.to_string())
    diffuse = peer[peer.dataset.str.startswith("sim_diffuse_")].copy()
    assert diffuse.loss.gt(0.10).all()
    diffuse["population_score"] = [
        oracle(r.retained, r.metric) for r in diffuse.itertuples()
    ]
    print(
        diffuse.groupby(["metric", "p"])[
            ["retained", "score", "population_score", "loss"]
        ]
        .mean()
        .round(6)
        .to_string()
    )
    req_r2 = 1 - 0.02 * V
    req_ba = V * np.cos(np.arccos(1 / np.sqrt(V)) + 0.02 * np.pi) ** 2
    for metric, width in (("R2", req_r2), ("BA", req_ba)):
        assert width > 30 / 37
        assert np.isclose(oracle(1, metric) - oracle(width, metric), 0.02)
        print(metric, "minimum retained fraction for a loss at most 0.02", width)


if __name__ == "__main__":
    check()
