"""Compare removal policies on separate latent-variable tasks before real-data timing."""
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
from research.substitute_peer.selector import select_v11
from research.vote_peer.selector import select_v12


SEEDS = range(882001, 882017)
GRID = dict(vote=0, close_vote=1, contrast_vote=2, close_contrast_vote=3, nearest=4, cost=5,
            weighted_vote=6, root_vote=7)
CONTROLS = dict(v4=select_v4, v6=select_unadjusted, v7=select_v7, v9=select_v9, v10=select_v10,
                v11=select_v11)


def designs(seed, p):
    rng = np.random.default_rng([seed, p, 173431])
    n = N_TRAIN + N_TEST
    a = rng.normal(size=(n, 1))
    b, weak = rng.normal(size=(2, n, 3))
    noise, base = rng.normal(size=n), rng.normal(size=(n, p))
    order, signs = rng.permutation(p), rng.choice([-1., 1.], size=p)
    for label, sigma in (("exact_group", 0.), ("noisy_group", .04), ("loose_group", .12)):
        x = base.copy()
        x[:, :8] = a + .06*x[:, :8]
        x[:, 8:10] = a + .17*b[:, :2]
        x[:, 10:16] = a + .17*b[:, 2:] + sigma*x[:, 10:16]
        x[:, 16:19] = weak - .33*a
        y = a[:, 0] + .4*(b[:, 0]-b[:, 1]+b[:, 2]) + .33*weak.sum(axis=1) + noise
        x = (x*signs)[:, order]
        for task in ("regression", "classification"):
            yield label, task, x, y if task == "regression" else np.where(y > 0., 1., -1.)

    for label, sigma, sign, strength in (("tight", .035, 1., .32), ("medium", .12, 1., .32),
                                         ("loose", .25, 1., .32), ("opposing", .09, -1., .32),
                                         ("no_hidden", .10, 1., 0.)):
        x = base.copy()
        x[:, :12] = a + sigma*x[:, :12]
        x[:, 12:15] = a + .15*b
        x[:, 15:18] = weak - strength*a
        y = a[:, 0] + .42*sign*b.sum(axis=1) + strength*weak.sum(axis=1) + noise
        x = (x*signs)[:, order]
        for task in ("regression", "classification"):
            yield label, task, x, y if task == "regression" else np.where(y > 0., 1., -1.)


def trials():
    for seed, p in product(SEEDS, (128, 512)):
        for design, task, x, y in designs(seed, p):
            args = x[:N_TRAIN], y[:N_TRAIN]
            kw = dict(task=task, seed=seed)
            arms = {name: f(*args, **kw)[0] for name, f in CONTROLS.items()}
            counts = {}
            for name, policy in GRID.items():
                arms[name], counts[name] = select_v12(*args, policy=policy, **kw)
            if len({len(a) for a in arms.values()}) != 1:
                raise ValueError("Inconsistent widths")
            values = scores(x, y, arms, task)
            for name, cols in arms.items():
                v = values["score_"+name]
                yield dict(seed=seed, p=p, task=task, design=design, method=name, score=v,
                           near=max(values.values())-v <= .01+1e-12,
                           harm=values["score_v11"]-v > .02+1e-12,
                           retry=counts.get(name, {}).get("replaced"),
                           extra=len(np.setdiff1d(cols, arms["v11"])), k=len(cols))


def run(folder):
    with threadpool_limits(1):
        frame = pd.DataFrame(trials())
    if len(frame) != len(SEEDS)*32*(len(GRID)+len(CONTROLS)):
        raise ValueError("Incomplete development set")
    records = []
    for name, block in frame.groupby("method"):
        hits = block.groupby("task").near.sum()
        records.append(dict(method=name, worst=hits.min(), total=hits.sum(), **hits.to_dict(),
                            harm=block.harm.sum(), extra=block.extra.sum(), policy=GRID.get(name)))
    grid = pd.DataFrame(records).sort_values(["worst", "total", "harm", "extra", "policy"],
                                            ascending=[False, False, True, True, True])
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder/"development.csv", index=False)
    grid.to_csv(folder/"grid.csv", index=False)
    print(grid.to_string(index=False))
    print("Preferred rule", next(k for k in grid.method if k in GRID))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
