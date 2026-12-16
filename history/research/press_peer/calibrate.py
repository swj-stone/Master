"""Choose the PRESS margin on synthetic data before timing any benchmark panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from research.crossfit_peer.selector import select_v8
from research.fused_peer.selector import select_v4
from research.vote_peer.selector import select_v12
from research.press_peer.selector import select_v13


SEEDS = range(885001, 885017)
MARGINS = (0., .5, 1., 1.5, 2.)
N = 768


def designs(seed, p):
    rng = np.random.default_rng([seed, p, 51857])
    a, b, c, d, e, err = rng.normal(size=(6, 2*N))
    raw = rng.normal(size=(2*N, p))
    order, signs = rng.permutation(p), rng.choice([-1., 1.], size=p)
    for name in ("group", "decoy", "hidden", "ordinary"):
        x = raw.copy()
        grouped = name in ("group", "decoy")
        x[:, :12] = a[:, None] + .08*raw[:, :12] if grouped else a[:, None] + 1.25*raw[:, :12]
        x[:, 12:14] = a[:, None] + .16*np.column_stack((b, c)) if grouped else np.column_stack((b,c))
        gain = 0. if name == "decoy" else .4
        y = a + .35*(b-c) + gain*(d+e) + err
        x[:, 14:16] = np.column_stack((d,e))
        if name != "ordinary":
            x[:, 14:16] -= gain*a[:, None]
        x = (x*signs)[:, order]
        for task in ("classification", "regression"):
            yield name, task, x, np.where(y > 0., 1., -1.) if task == "classification" else y


def score(x, y, cols, task):
    z = x[:, cols]
    z = (z - z[:N].mean(axis=0))/z[:N].std(axis=0)
    t, truth = y[:N], y[N:]
    a, mean = z[:N], t.mean()
    gram = a.T @ a
    gram.flat[::len(gram)+1] += np.sqrt(N)
    pred = z[N:] @ solve(gram, a.T @ (t-mean), assume_a="pos") + mean
    if task == "regression":
        return 1.-np.sum((truth-pred)**2)/np.sum((truth-truth.mean())**2)
    return .5*((pred[truth>0]>0).mean()+(pred[truth<0]<=0).mean())


def trials():
    for seed in SEEDS:
        for p in (128, 2048):
            for design, task, x, y in designs(seed, p):
                train, kw = (x[:N], y[:N]), dict(task=task, seed=seed)
                base, v8, v12 = (f(*train, **kw)[0] for f in (select_v4, select_v8, select_v12))
                if not len(base) == len(v12) == len(v8):
                    raise ValueError("Different control widths")
                cache = {}

                def evaluate(cols):
                    key = cols.tobytes()
                    if key not in cache:
                        cache[key] = score(x, y, cols, task)
                    return cache[key]

                old, previous, start = evaluate(v12), evaluate(v8), evaluate(base)
                outcomes = []
                for margin in MARGINS:
                    cols, info = select_v13(*train, margin=margin, **kw)
                    if len(cols) != len(base):
                        raise ValueError("Inconsistent exchange width")
                    outcomes.append(dict(seed=seed, p=p, design=design, task=task, margin=margin,
                                         score=evaluate(cols), v4=start, v8=previous, v12=old,
                                         proposed=info["proposed"], accepted=info["accepted"],
                                         generated=info["generated"]))
                best = max([start, previous, old, *(r["score"] for r in outcomes)])
                for row in outcomes:
                    yield dict(**row, near=best-row["score"]<=.01+1e-12,
                               harm=start-row["score"]>.02+1e-12, regret=best-row["score"])


def run(folder):
    with threadpool_limits(1):
        frame = pd.DataFrame(trials())
    if len(frame)!=len(SEEDS)*16*len(MARGINS) or not np.isfinite(frame.regret).all():
        raise ValueError("Incomplete development panel")
    records = []
    for z, g in frame.groupby("margin"):
        hits = g.groupby("task").near.sum()
        records.append(dict(margin=z, worst=hits.min(), hits=hits.sum(), **hits.to_dict(),
                            harm=g.harm.sum(), regret=g.regret.mean(), accepted=g.accepted.sum(),
                            wide_accepted=g[g.generated.gt(0)].accepted.sum()))
    grid = pd.DataFrame(records).sort_values(["worst", "hits", "harm", "regret", "margin"],
                                            ascending=[False, False, True, True, True])
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder/"development.csv", index=False)
    grid.to_csv(folder/"grid.csv", index=False)
    print(grid.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    run(parser.parse_args().evidence)
