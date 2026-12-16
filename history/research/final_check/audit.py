"""Test the width identities and residual decision with an explicit sampled design."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research.adaptive_peer.diagnostic import moments
from research.final_check.benchmark import cases, panels
from research.final_check.selector import chosen, prepare
from research.final_check.summarize import frames, HASHES


def occupancy(s, b, m, rate=1.5):
    pos = s > 0
    q = s[pos]
    if len(q) == 0:
        return len(s), np.zeros_like(s), 0.0, 0.0, 0.0
    w = q * q / (q + b)
    w = w / w.sum()
    pi = np.zeros_like(s)
    pi[pos] = w
    t = int(np.ceil(rate * len(w)))
    d = 1 / (w @ w)
    u = np.sum(1 - (1 - w) ** t)

    def expected(x):
        return x * (1 - (1 - 1 / x) ** t)

    a = min(u, d) if len(s) >= m else u
    if not expected(d) - 1.0e-7 <= a <= expected(len(w)) + 1.0e-7:
        raise ValueError("Violation of the expected occupancy bound")
    near = round(a)
    k = int(np.ceil(near if abs(a - near) <= 64 * np.finfo(float).eps * a else a))
    return min(len(q), k), pi, d, u, expected(d)


def refit(y, task, seed, z, s, k):
    """Refit with the augmented ridge design, then form residuals explicitly."""
    m, p = z.shape
    fraction, exponent = np.frexp(s)
    s = np.ldexp(np.rint(fraction * 2**30), exponent - 30)
    base = np.sort(np.argsort(-s, kind="stable")[:k])
    if k < 3 or k == p:
        return base, base, 0
    peers = np.random.default_rng([int(seed), 963221]).choice(p, 8, replace=False)
    b = np.intersect1d(base, peers)
    budget = min(k // 2, p - k, k - len(b))
    if not len(b) or budget == 0:
        return base, base, 0
    cc = z[:, b].T @ z[:, base] / m
    cc[b[:, None] == base] = 0.0
    if np.max((cc**2).sum(1)) <= max(1.0, (k - 1) / 4):
        return base, base, 0
    rows = np.arange(m, dtype=np.int64)
    if len(y) > m:
        prepare().sample_rows(len(y), m, seed, rows.ctypes.data)
    a = y[rows]
    if task == "classification":
        labels, ids = np.unique(a, return_inverse=True)
        a = np.eye(len(labels))[ids]
    else:
        a = (a / a.std())[:, None]
    a = a - a.mean(0)
    free = np.setdiff1d(base, b)
    order = free[np.argsort(-s[free], kind="stable")]
    protected = np.union1d(b, order[: k - len(b) - budget])
    design = np.vstack([z[:, b], m**0.25 * np.eye(len(b))])
    rhs = np.pad(a, ((0, len(b)), (0, 0)))
    r = a - z[:, b] @ np.linalg.lstsq(design, rhs, rcond=None)[0]
    values = ((z.T @ r) ** 2).sum(1)
    values[base] += m * np.sum(r * r) / (m - 1)
    values[protected] = -np.inf
    return (
        base,
        np.union1d(protected, np.argsort(-values, kind="stable")[:budget]),
        budget,
    )


def analyze(folder, aux):
    data = frames(folder)
    records = []
    for case, i, _ in cases(aux):
        row = data["peer"].loc[i]
        assert tuple(row[HASHES]) == panels.input_hashes(case)
        x = case.selection_X()
        kw = dict(task=case.task, seed=case.seed)
        cols, info = chosen(x, case.y, **kw)
        assert row.cols_sha == panels.bench.digest(cols)
        p = x.shape[1]
        rec = dict(case_id=i, dataset=row.dataset, p=p, k=len(cols), **info)
        if p > 32:
            m = min(384, len(case.y))
            scaled, _, _, rank, b = moments(x, case.y, case.task, case.seed)
            energy = b * (m - 1) * (m + np.sqrt(m)) / m
            rank[rank <= (32 * m * np.finfo(float).eps) ** 2 * max(1.0, energy)] = 0.0
            k, pi, d, u, lo = occupancy(rank, b, m)
            start, finish, budget = refit(
                case.y,
                case.task,
                case.seed,
                scaled.T * np.sqrt(m + np.sqrt(m)),
                rank,
                k,
            )
            rec.update(
                active=int((rank > 0).sum()),
                d=d,
                u=u,
                lower=lo,
                cap=int(p >= m and d < u),
                ref_k=k,
                ref_same=np.array_equal(cols, finish),
                ref_budget=budget,
                initial_mass=pi[start].sum(),
                final_mass=pi[cols].sum(),
                ref_outside=len(np.setdiff1d(finish, cols)),
            )
            if not rec["ref_same"]:
                assert len(cols) == k and budget == info["activated"] == 0
                removed = np.setdiff1d(finish, cols)
                added = np.setdiff1d(cols, finish)
                rec["cutoff_gap"] = rank[removed].max() - rank[added].min()
                rec["relative_gap"] = rec["cutoff_gap"] / rank[removed].max()
                rec["ref_score"] = case.score(*case.predict(finish))
            if k == len(cols) and np.array_equal(cols, finish) and info["exchanged"]:
                rec["initial_score"] = float(case.score(*case.predict(start)))
            else:
                rec["initial_score"] = row.score if not info["exchanged"] else np.nan
            for name, c in [("low", 1.0), ("high", 2.0)]:
                alt = occupancy(rank, b, m, rate=c)[0]
                rec["width_" + name] = alt
                if not aux:
                    if alt == k and rec["ref_same"]:
                        score = row.score
                    else:
                        _, subset, _ = refit(
                            case.y,
                            case.task,
                            case.seed,
                            scaled.T * np.sqrt(m + np.sqrt(m)),
                            rank,
                            alt,
                        )
                        score = float(case.score(*case.predict(subset)))
                    rec["score_" + name] = score
        records.append(rec)
    a = pd.DataFrame(records).sort_values("case_id")
    a.to_csv(folder / "audit.csv", index=False)
    w = a[a.p > 32]
    if w.empty:
        print("Checked", len(a), "no wide cases")
        return
    print(
        "Checked",
        len(a),
        "wide",
        len(w),
        "identical width",
        (w.ref_k == w.k).sum(),
        "identical set",
        w.ref_same.sum(),
        "active",
        a.activated.sum(),
        "changes",
        a.exchanged.gt(0).sum(),
    )
    print(
        w[~w.ref_same.astype(bool)][
            ["case_id", "dataset", "ref_k", "k", "ref_outside"]
        ].head(16)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--aux", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        analyze(args.folder, args.aux)
