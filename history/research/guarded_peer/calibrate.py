"""Freeze V10 parameters on generated development tasks, never on the 426 replays."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.consensus_peer.selector import select_v9
from research.crossfit_peer.mechanism import N_TRAIN, N_TEST, scores
from research.fused_peer.selector import select_v4
from research.guarded_peer.selector import select_v10
from research.innovation_peer.selector import select_v7
from research.residual_peer.selector import select_unadjusted


GRID = {f"r{r}_b{b}": (r, b) for r, b in product((.8, .9, .975), (1., 1.5, 2.))}
SEEDS = range(878001, 878017)
DESIGNS = ("masked", "copies", "plain", "strong_only", "diffuse", "contrast")


def designs(seed, p):
    rng = np.random.default_rng([seed, p, 87421])
    n = N_TRAIN + N_TEST
    a, weak, b = rng.normal(size=(n, 1)), rng.normal(size=(n, 5)), rng.normal(size=(n, 1))
    noise, x0 = rng.normal(size=n), rng.normal(size=(n, p))
    order = rng.permutation(p)
    signs = rng.choice([-1., 1.], size=p)
    for design in DESIGNS:
        x = x0.copy()
        copies = 1 if design == "diffuse" else (12 if p == 128 else 48)
        x[:, :copies] = a + .18*x[:, :copies]
        y = a.ravel() + noise
        if design == "contrast":
            x[:, :copies] += .22*b*np.where(np.arange(copies) % 2, 1., -1.)
            y += .65*b.ravel()
        elif design != "strong_only":
            y += .32*weak.sum(axis=1)
            x[:, -5:] = weak - (.32*a if design in ("masked", "copies") else 0.)
            if design == "copies":
                x[:, -16:-5] = x[:, -5:-4] + .04*x[:, -16:-5]
        x = (x*signs)[:, order]
        for task in ("regression", "classification"):
            yield design, task, x, y if task == "regression" else np.where(y > 0, 1., -1.)


def trials():
    for seed, p in product(SEEDS, (128, 512)):
        for design, task, x, y in designs(seed, p):
            data = x[:N_TRAIN], y[:N_TRAIN]
            cfg = dict(task=task, seed=seed)
            arms = {k: op(*data, **cfg)[0] for k, op in (
                ("v4", select_v4), ("v6", select_unadjusted), ("v7", select_v7), ("v9", select_v9))}
            counts = {}
            for name, (r, b) in GRID.items():
                arms[name], counts[name] = select_v10(*data, rho=r, penalty=b, **cfg)
            if len({len(v) for v in arms.values()}) != 1:
                raise ValueError("Widths do not match")
            result = scores(x, y, arms, task)
            for name, cols in arms.items():
                value = result["score_"+name]
                yield dict(seed=seed, p=p, design=design, task=task, method=name, k=len(cols),
                           score=value, near=max(result.values())-value <= .01+1e-12,
                           harm=result["score_v4"]-value > .02+1e-12,
                           swaps=len(np.setdiff1d(cols, arms["v4"])),
                           updates=counts.get(name, {}).get("updates"))


def run(folder):
    with threadpool_limits(1):
        frame = pd.DataFrame(trials())
    if len(frame) != len(SEEDS)*4*len(DESIGNS)*(len(GRID)+4):
        raise ValueError("Incomplete grid")
    ranks = []
    for name, sub in frame.groupby("method"):
        hits = sub.groupby("task").near.sum()
        ranks.append(dict(method=name, worst=hits.min(), total=hits.sum(), **hits.to_dict(),
                          harm=sub.harm.sum(), updates=sub.updates.sum(min_count=1),
                          swaps=sub.swaps.sum()))
    grid = pd.DataFrame(ranks).sort_values(["worst", "total", "harm", "updates", "method"],
                                          ascending=[False, False, True, True, True])
    winner = next(k for k in grid.method if k in GRID)
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "development.csv", index=False)
    grid.to_csv(folder / "grid.csv", index=False)
    print(grid.to_string(index=False))
    print("V10 winner", winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
