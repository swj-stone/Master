"""V12 audit only. Refit augmented least squares and scan *all* current peers."""
import numpy as np

from research.consensus_peer.test_selector import response
from research.guarded_peer.test_selector import reference as old_path
from research.vote_peer.selector import DEFAULT_LIMIT, DEFAULT_POLICY, DEFAULT_RHO, DEFAULT_PENALTY


def reference(x, y, task, seed, rho=DEFAULT_RHO, penalty=DEFAULT_PENALTY, limit=DEFAULT_LIMIT,
              policy=DEFAULT_POLICY, trace=None, *, check_peers=True, strict=False, partial=False):
    """Reuse the original vote order and V10 initial screen, never the native sweeps."""
    if trace is None:
        trace = {}
    prior, stats = old_path(x, y, task, seed, rho, penalty, trace)
    stats.update(attempted=0, replaced=0, checked=0, blocked=0)
    log, rejected = [], set()
    trace.update(log=log, rejected=rejected)
    if not stats["adaptive"]:
        return prior, stats
    base, fixed = trace["base"], trace["fixed"]
    stats.update(budget=0, exchanged=0, updates=0)
    outside, initial = trace["outside"], trace["initial"]
    if not len(outside):
        return base, stats
    stats["attempted"] = 1
    if initial[outside[0]] <= trace["fee"]:
        return base, stats
    z, rank, noise, fee = (trace[h] for h in ("z", "rank", "noise", "fee"))
    m = len(z)
    w = z[:, fixed] @ np.sign(z[:, fixed].T @ z[:, fixed[0]])
    w -= w.mean()
    w *= np.sqrt(m) / np.linalg.norm(w)
    cor = z.T @ w / m
    free = np.setdiff1d(base, fixed)
    pool = free[abs(cor[free]) >= rho]
    if not len(pool):
        return base, stats
    eligible = pool[np.lexsort((pool, -abs(cor[pool])))[:12]]
    other = free[(abs(cor[free]) < rho) & (initial[free] > noise)]
    context = other[np.lexsort((other, -initial[other]))[:4]]
    local = list(np.r_[eligible, context])
    budget = min(8, len(eligible), len(base)//2, len(outside))
    stats.update(replaced=1, budget=budget)
    target = response(y, m, task, seed)
    tol = 1.e-10 * max(1., np.sum(target**2))
    selected = set(base)
    ridge = m**.25
    nc = target.shape[1]

    def fit(ids, extras):
        # Refit with an unpenalized intercept-free projection onto w.
        n = len(ids)
        a = np.vstack((np.column_stack((w, z[:, ids])), ridge*np.eye(n, n+1, k=1)))
        b = np.pad(np.column_stack((target, z[:, outside], z[:, extras])), ((0, n), (0, 0)))
        res = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        err, features, last = np.split(res, (nc, nc+len(outside)), axis=1)
        gain = np.sum((features.T @ err)**2, axis=1) / (np.sum(features**2, axis=0)+np.sqrt(m))
        return np.sum(err**2), gain, np.sum(last**2)/m

    def contrast(a, b, r):
        var = 1.-r*r
        if var <= 128*np.finfo(float).eps:
            return 0.
        diff = z[:, a]-r*b
        return np.sum((diff @ target)**2)/(var*(m+np.sqrt(m)))

    def novelty(a, h, r):
        if not partial:
            return contrast(a, z[:, h], r)
        # Exploratory ablation only. Account for suppression by the pooled
        # direction before asking whether the two measurements differ.
        basis = np.column_stack((w, z[:, h]))
        residual = z[:, a] - basis @ np.linalg.lstsq(basis, z[:, a], rcond=None)[0]
        var = residual @ residual / m
        if var <= 128*np.finfo(float).eps:
            return 0.
        return np.sum((residual @ target)**2)/(var*(m+np.sqrt(m)))

    while len(log) < budget:
        before, strengths, _ = fit(local, [])
        pairs = []
        for d in eligible:
            if d not in selected:
                continue
            kept = [q for q in local if q != d]
            loss, gains, fraction = fit(kept, [d])
            cost = loss - before
            if cost > noise or fraction > limit:
                continue
            proxy, r = w, cor[d]
            for h in eligible:
                if h != d and h in selected:
                    t = z[:, d] @ z[:, h] / m
                    if abs(t) > abs(r)+1.e-12:
                        r, proxy = t, z[:, h]
            gap = max(0., 1.-r*r)
            if policy in (2, 3) and contrast(d, proxy, r) > (1+np.log1p(len(eligible)))*noise:
                continue
            key = rank[d]
            if policy in (1, 3) and gap > .25/np.sqrt(m):
                key += np.sum(target**2)
            if policy >= 4:
                key = (gap, cost, key*gap, key*np.sqrt(gap))[policy-4]
            for a, strength, delta in zip(outside, strengths, gains-cost):
                if a not in selected and delta > fee:
                    pairs.append((a, d, strength, key, delta, cost, fraction, gap))

        # A rejected proposal is permanently removed. The second interval
        # test in C is deliberately omitted: enumerate all k peers here.
        while True:
            best = None
            for entry in pairs:
                a, d, strength, key = entry[:4]
                if a in rejected:
                    continue
                if best is None or strength > best[2]+tol or (
                        abs(strength-best[2]) <= tol and (a < best[0] or
                        (a == best[0] and (key < best[3]-tol or
                         (abs(key-best[3]) <= tol and d > best[1]))))):
                    best = entry
            if best is None:
                return np.array(sorted(selected)), stats
            a, d = best[:2]
            stats["checked"] += 1
            peers = sorted(selected)
            r = z[:, peers].T @ z[:, a]/m
            near = np.flatnonzero(abs(r) >= .95)
            if not check_peers or not len(near) or (not strict and all(
                    novelty(a, peers[t], r[t]) > fee for t in near)):
                break
            rejected.add(a)
            stats["blocked"] += 1
        local[local.index(d)] = a
        selected.remove(d)
        selected.add(a)
        after = fit(local, [])[0]
        if not np.isclose(before-after, best[4], atol=1.e-8, rtol=1.e-8):
            raise AssertionError("Acceptance gain differs from refit")
        log.append(dict(incoming=a, removed=d, gain=best[4], cost=best[5],
                        reconstruction=best[6], gap=best[7], near=len(near), fee=fee, noise=noise))
        stats["updates"] += 1
        stats["exchanged"] += 1
    return np.array(sorted(selected)), stats
