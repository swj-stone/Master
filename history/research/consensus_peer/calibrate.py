"""Choose the V9 operating point on synthetic development data only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.selector import select_v9
from research.crossfit_peer.mechanism import N_TRAIN, N_TEST, scores
from research.fused_peer.selector import select_v4
from research.residual_peer.selector import select_unadjusted


GRID = {f"r{rho}_b{b}": (rho, b) for rho, b in product((.8, .9, .975), (0., 1., 2.))}
SEEDS = range(867001, 867017)
TASKS = ("classification", "regression")


def inputs():
    for seed, p in product(SEEDS, (96, 384)):
        rng = np.random.default_rng([9816, seed, p])
        latent = rng.normal(size=(N_TRAIN+N_TEST, 5))
        primary = latent[:, :1]
        weak = latent[:, 1:]
        noise = rng.normal(size=len(latent))
        order = rng.permutation(p)
        design = rng.normal(size=(len(latent), p))
        for label, copies, sigma, strength, cancel in (
            ("local", 6, .12, .32, 0.),
            ("block", p//3, .32, .32, 0.),
            ("masked", p//5, .16, .40, .40),
            ("no_weak", p//4, .24, 0., 0.),
        ):
            x = design.copy()
            x[:, :4] = weak - cancel*primary
            x[:, 4:4+copies] = primary*np.where(np.arange(copies) % 2, -1, 1) + sigma*x[:, 4:4+copies]
            response = primary.ravel() + strength*weak.sum(axis=1) + noise
            for task in TASKS:
                y = np.where(response > 0, 1., -1.) if task == "classification" else response
                yield seed, p, label, task, x[:, order], y


def evaluate():
    for seed, p, design, task, x, y in inputs():
        data = (x[:N_TRAIN], y[:N_TRAIN])
        kw = dict(task=task, seed=seed)
        arms = dict(v4=select_v4(*data, **kw)[0], v6=select_unadjusted(*data, **kw)[0])
        info = {}
        for name, (rho, penalty) in GRID.items():
            cols, info[name] = select_v9(*data, rho=rho, penalty=penalty, **kw)
            arms[name] = cols
        if len(set(map(len, arms.values()))) != 1:
            raise ValueError("Development widths differ")
        values = scores(x, y, arms, task)
        best = max(values.values())
        for name in arms:
            value = values["score_" + name]
            yield dict(seed=seed, p=p, design=design, task=task, method=name,
                       k=len(arms[name]), score=value, regret=best-value,
                       near=best-value <= .01+1e-12, adaptive=info.get(name, {}).get("adaptive", 0),
                       exchanged=len(np.setdiff1d(arms[name], arms["v4"])))


def run(folder):
    data = pd.DataFrame(evaluate())
    if len(data) != 256 * (len(GRID) + 2):
        raise ValueError("Incomplete development grid")
    results = []
    for name, sub in data.groupby("method"):
        hit = sub.groupby("task").near.sum()
        results.append(dict(method=name, worst=hit.min(), total=hit.sum(), **hit.to_dict(),
                            activated=sub.adaptive.sum(), swaps=sub.exchanged.sum()))
    ranks = pd.DataFrame(results).sort_values(["worst", "total", "swaps", "method"],
                                              ascending=[False, False, True, True])
    winner = next(name for name in ranks.method if name in GRID)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "development.csv", index=False)
    ranks.to_csv(folder / "grid.csv", index=False)
    print(ranks.to_string(index=False))
    print(f"V9 grid winner: {winner}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    with threadpool_limits(1):
        run(parser.parse_args().evidence)
