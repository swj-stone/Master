"""Independent reference for the profiled empirical-risk surrogate, without pruning."""
import numpy as np

from research.joint_peer.verify import reference


def exhaustive(x, y, task, trace, *, reassociate=False):
    """Direct ridge fits, every mask, every admissible width and local scale."""
    s, base = trace["scores"], trace["base"]
    m, k, n, p = len(trace["rows"]), len(base), trace["n"], trace["p"]
    c = trace["c"]
    b = m*trace["energy"]/((m-1)*(m+np.sqrt(m)))
    # The evaluation order of a single weight can change which boundary
    # columns tie. Keep the archived arithmetic by default and explicitly
    # test the alternative order in the sensitivity audit.
    a = s**2/(s+b) if reassociate else s*(s/(s+b))
    mass = a.sum()
    denom = m*p*(2+8+c) + n*k*(k+1+c)
    order = np.lexsort((-base, a))
    order = order[~np.isin(base[order], trace["context"])]
    old = trace.get("removed", np.empty(0, dtype=int))
    inc = trace.get("incoming", np.empty(0, dtype=int))
    credits = reference(x, y, task, trace) if len(old) else np.zeros(1)
    credits /= trace["norm"]
    count, best = 0, None
    for mask, credit in enumerate(credits):
        swap = (mask & (1<<np.arange(len(old)))) != 0
        available = order[~np.isin(base[order], old[swap])]
        limit = 0 if trace["fixed"] else min(k//4, len(available))
        removed = np.r_[0., np.cumsum(a[available[:limit]])]
        removed = removed[removed <= mass/np.sqrt(m)]
        left = k-np.arange(len(removed))
        for rid, lam in enumerate((np.sqrt(m), m/4, m), 1):
            if trace["ridge"] not in (0, rid):
                continue
            h = m/(m+lam)
            loss = (removed+(1-h)**2*(mass-removed)+left*h*h*b)/mass
            total = loss+trace["price"]*n*left*(left+c+1)/denom-credit
            count += len(left)
            d = int(np.argmin(total))
            if best is None or total[d] < best[0]:
                choose = np.union1d(np.setdiff1d(base, np.r_[old[swap], base[available[:d]]]), inc[swap])
                best = (total[d], choose, rid, mask)
    return (*best, count)
