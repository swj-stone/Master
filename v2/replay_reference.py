"""Replay the earlier G/H comparison using the v2 Gaussian design without modifying the main run."""

import argparse
from pathlib import Path
from statistics import fmean

import stage3_simulations as sim
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t
from threadpoolctl import threadpool_limits

import ref_risk


def choose(values):
    return [i for i, x in enumerate(values) if x <= min(values) + sim.EPS]


def replay(seed):
    rows = []
    with threadpool_limits(limits=1):
        for rho in sim.RHO_GRID:
            _, pairs, streams = sim._spawn_layout(seed)
            beta = np.zeros((2, 8))
            cov = np.eye(8)
            for j, (s, p) in enumerate(pairs):
                beta[:, s] = [1 - 0.25 * j, 0.25 + 0.25 * j]
                cov[s, p] = cov[p, s] = rho

            def draw(idx, n):
                x, eps = sim._paired_covariates(streams[idx], n, rho, pairs)
                return x, x @ beta[idx % 2] + eps

            train = [draw(j, sim.N_FIT_PER_COHORT) for j in (0, 1)]
            x = np.vstack([a for a, b in train])
            y = np.concatenate([b for a, b in train])
            var = float(y.var())
            lam = sim.tune_linear_penalty(x, y, False, np.array([]), var)
            b0, w = sim._batched_scaled_ridge(x, y, lam)
            val = []
            for k in (2, 3):
                z, v = draw(k, sim.N_VAL_PER_COHORT)
                val.append(
                    np.maximum(0, 1 - (v[:, None] - (z @ w.T + b0)) ** 2 / var).mean(
                        axis=0
                    )
                )
            valid = ref_risk.segment(*val)
            g = choose(ref_risk.costs(valid, "global")["p1"])
            h = choose(ref_risk.costs(valid, "restricted")["p1"])
            menus = sim.freeze_menus(*val)
            fixed = {
                d: [[0, 1, next(m for p, q, m in reversed(steps) if 2 * p <= q)]]
                for d, steps in menus.items()
            }
            pop = [
                sim._analytic_clipped_gaussian_utility(b0, w, vec, cov, 1.0, var)
                for vec in beta
            ]
            for metric, scores in [
                ("Rv", ref_risk.segment(*pop)),
                ("Fixed", ref_risk.locked(fixed, *pop)),
                ("L", ref_risk.locked(menus, *pop)),
            ]:
                for target, label in [("G", "global"), ("H", "restricted")]:
                    c = ref_risk.costs(scores, label)["p1"]
                    ga = fmean(c[i] for i in g)
                    ha = fmean(c[i] for i in h)
                    rows.append(
                        dict(
                            seed=seed,
                            rho=rho,
                            metric=metric,
                            target=target,
                            G_all=ga,
                            H_all=ha,
                            H_minus_G=ha - ga,
                            changed=int(g != h),
                            G_mask=sum(1 << i for i in g),
                            H_mask=sum(1 << i for i in h),
                        )
                    )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    n = 6 if args.smoke else sim.DEFAULT_N_SEEDS
    out = Path(__file__).resolve().parent / "outputs"
    if args.smoke:
        out /= "smoke"
    out /= "extended"
    out.mkdir(exist_ok=True, parents=True)
    data = Parallel(n_jobs=args.workers, prefer="processes", verbose=5)(
        delayed(replay)(seed) for seed in range(sim.SEED_START, sim.SEED_START + n)
    )
    frame = pd.DataFrame(row for batch in data for row in batch)
    assert len(frame) == n * 12 * 3 * 2
    frame.to_csv(out / "simA_reference_seeds.csv", index=False, lineterminator="\n")
    result = []
    for (rho, m, target), x in frame.groupby(["rho", "metric", "target"]):
        d = x.H_minus_G
        assert len(d) == n
        radius = t.ppf(0.975, n - 1) * d.sem()
        result.append(
            dict(
                rho=rho,
                metric=m,
                target=target,
                n=n,
                changed=int(x.changed.sum()),
                G_all=x.G_all.mean(),
                H_all=x.H_all.mean(),
                H_minus_G=d.mean(),
                low=d.mean() - radius,
                high=d.mean() + radius,
                wins=(d < -sim.EPS).sum(),
                ties=(d.abs() <= sim.EPS).sum(),
                losses=(d > sim.EPS).sum(),
            )
        )
    pd.DataFrame(result).to_csv(
        out / "simA_reference_summary.csv", index=False, lineterminator="\n"
    )
    print(f"Checked {n * 12} matched Gaussian panels at both targets.")


if __name__ == "__main__":
    main()
