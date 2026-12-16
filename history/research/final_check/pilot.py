"""Development comparisons. Same widths and predictor, exploratory scores only."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from research.fused_peer import selector as fused
from research.residual_peer.selector import select_unadjusted
from research.selective_peer.benchmark import inputs
from research.fast_single.selector import _response


def matrices(x, case):
    n, p = x.shape
    m = min(n, 384)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        fused.prepare().sample_rows(n, m, case.seed, rows.ctypes.data)
    y, _, c, energy = _response(case.y, rows, case.task)
    if c:
        y = np.eye(c)[y.astype(int)]
        y -= y.mean(0)
        if c == 2:
            y = y[:, :1]
    else:
        y = y[:, None]
    z = x[rows].astype(float)
    z -= z[0].copy()
    z -= z.mean(0)
    sd = np.sqrt((z * z).mean(0))
    z /= np.where(sd > 0, sd, 1.0)
    return z, y


def path(z, y, k, base):
    m, p = z.shape
    rhs = z.T @ y
    r = rhs.copy()
    d = r.copy()
    beta = np.zeros_like(r)

    def norm(x):
        return (x * x).sum(0)

    active = norm(r) > 0
    ids = np.arange(p)
    total = norm(r)
    for t in range(1, 10):
        u = z.T @ (z @ d) + np.sqrt(m) * d
        ss = norm(r)
        alpha = np.divide(ss, (u * d).sum(0), out=np.zeros_like(ss), where=active)
        beta += d * alpha
        r -= u * alpha
        ns = norm(r)
        active &= ns > 1.0e-20 * total
        d = r + d * np.divide(ns, ss, out=np.zeros_like(ns), where=active)
        if t in (2, 4, 8):
            scores = (beta * beta).sum(1)
            yield f"cg{t}", np.sort(np.lexsort((ids, -scores))[:k])
            bid = scores.copy()
            bid[base] += np.mean(scores)
            yield f"protected{t}", np.sort(np.lexsort((ids, -bid))[:k])
            marginal = (rhs * rhs).sum(1)
            yield f"blend{t}", np.sort(np.lexsort((ids, -(marginal * scores)))[:k])


def pilot():
    raw = pd.read_csv(
        Path(__file__).parents[1] / "group_peer/evidence/paired.csv",
        keep_default_na=False,
    )
    old = raw[raw.arm == "unadjusted"].set_index("case_id")
    rec = []
    for case, i, _ in inputs(set(range(405))):
        if sparse.issparse(case.X) or case.X.shape[1] > 1024:
            continue
        x = case.selection_X()
        a = old.loc[i]
        cols, _ = select_unadjusted(x, case.y, task=case.task, seed=case.seed)
        if len(cols) != a.k:
            raise ValueError(i)
        record = {"i": i}
        cache = {tuple(cols): a.score}
        for method, support in path(*matrices(x, case), len(cols), cols):
            key = tuple(support)
            if key not in cache:
                cache[key] = case.score(*case.predict(support))
            record[method] = cache[key]
        rec.append(record)
        if len(rec) % 60 == 0:
            print(len(rec), flush=True)
    path_out = Path("results/minpi-study/final-pilot-1215")
    path_out.mkdir(exist_ok=False, parents=True)
    pd.DataFrame(rec).sort_values("i").to_csv(path_out / "scores.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        pilot()
