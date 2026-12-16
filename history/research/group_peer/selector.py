"""Single-peer V16. Keep the V15 search and check the joint value of its proposed deletions."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
from scipy import sparse

from research.crossfit_peer import selector as v8
from research.fast_single.selector import PEERS, ROWS, _native_csr
from research.fused_peer import selector as v4
from research.lowdim.build_native import FLAGS
from research.triage_peer import selector as v15
from research.selective_peer.selector import _Matrix, _matrix


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("group.c")
    root = src.parents[1]
    sources = (src, root / "selective_peer/kernels.c", root / "peer_validation/marginal.c",
               root / "peer_crossover/all_peers.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/group-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V16")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
        if sys.platform != "win32":
            shared.append("-fPIC")
        try:
            subprocess.run([compiler, *FLAGS, *shared, str(src), str(sources[-1]),
                            "-o", str(tmp), "-lm"], check=True)
            if not out.exists():
                os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(out))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.gains.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, integer, ptr,
                          integer, ptr, integer, integer, integer, ptr]
    return lib


COUNTERS = (*v15.COUNTERS, "offered", "checked", "n_group")
MIN_ROWS = 64
# Scale for trading a fraction of the modeled work against a fraction of
# response energy. A sensitivity run checks both half and double this price.
PRICE = 2./np.sqrt(ROWS)
OVERHEAD = 4.
SALT = 0x276F1941


def _restore_set(t, info):
    """Retain the V15 exchanges even if its deletion step is rejected."""
    if not info["accepted"]:
        return t["base"]
    mask = (t["mask"] & (1 << np.arange(info["proposed"]))) != 0
    base = t["base"].copy()
    base[np.searchsorted(base, t["removed"][mask])] = t["incoming"][mask]
    base.sort()
    return base


def _partition(t, cols, k):
    # Order by decreasing vote so that deleting the last w columns removes
    # the weakest group. Increasing id breaks ties as in V15.
    base = t["base"]
    tail = ~np.isin(base, cols, assume_unique=True)
    if t["mask"]:
        bits = (t["mask"] & (1 << np.arange(len(t["removed"])))) != 0
        tail[np.searchsorted(base, t["removed"][bits])] = False
    ids, votes = base[tail], t["scores"][tail]
    if len(ids)+len(cols) != k:
        raise ValueError("Inconsistent V15 deletion set")
    return np.concatenate((cols, ids[np.lexsort((ids, -votes))]))


def _group_rows(t, seed):
    avoid = t["rows"]
    if "validation" in t:
        avoid = np.sort(np.concatenate((avoid, t["validation"])))
    return v8.validation_rows(avoid, t["n"], int(seed) ^ SALT)


def _gains(x, y, task, t, extra, ids, r, w):
    indices = np.concatenate((t["rows"], extra))
    target, _, classes, _ = v4._target(v15.prepare(), np.asarray(y), indices, task)
    target = np.ascontiguousarray(target, dtype=np.float64)
    owner, native, view = _matrix(x, indices)
    gain = np.zeros(3, dtype=np.float64)
    rc = prepare().gains(ct.byref(view), native.ctypes.data, ROWS, len(extra), t["p"],
                         target.ctypes.data, classes, ids.ctypes.data, len(ids), r, w,
                         gain.ctypes.data)
    if rc == -1:
        raise MemoryError("Unable to allocate V16 projection workspace")
    if rc < 0 or not np.isfinite(gain).all():
        raise ValueError("Invalid group projection or nonfinite data")
    return None if rc else gain


def _choose(d, w, gain, rewards):
    if gain is None:
        return 0
    # Net utility of the two reductions relative to restoring the entire tail.
    small = rewards[0] - gain[2]
    large = rewards[1] - (gain[1]+gain[2])
    if large > max(0., small):
        return d
    return w if small > 0. else 0


def select_v16(X, y, *, task, seed=1129, trace=None, price=PRICE, overhead=OVERHEAD):
    """Restore a tail at fixed exchanges. Uses no evaluator or downstream estimator."""
    if not np.isfinite(price) or not np.isfinite(overhead) or min(price, overhead)<0.:
        raise ValueError("Expected finite non-negative price and overhead")
    t = {} if trace is None else trace
    cols, info = v15.select_v15(X, y, task=task, seed=seed, trace=t)
    d = info["deleted"]
    info.update(offered=d, checked=0, n_group=0)
    if not d:
        return cols, info

    k, w = len(cols)+d, d//2
    n, p, c = t["n"], t["p"], t["c"]
    l = min(ROWS, n-ROWS-info["n_validation"])
    csr = sparse.issparse(X)
    density = min(1., X.nnz / (n*p)) if csr else 1.
    # Expected work of standardization, RHS and triangular feature products.
    # For sparse input use rho for a stored value and rho^2 for co-occurrence.
    def saving(z):
        return n*z*density*(density*(2*k-z)+1+c)
    scan = ROWS*p*(2+PEERS+c)
    cost = (ROWS+l)*k*density*(c+2) + (p if csr else 0)
    rewards = (price*saving(w)/(scan+saving(k)), price*saving(d)/(scan+saving(k)))
    if trace is not None:
        t.update(narrow=cols, budget=cost*overhead, opportunity=saving(d), rewards=rewards)
    delete = 0
    if l >= MIN_ROWS and saving(d) >= cost*overhead:
        x = _native_csr(X) if csr else np.asarray(X)
        ids = _partition(t, cols, k)
        extra = _group_rows(t, seed)
        gain = _gains(x, y, task, t, extra, ids, len(cols), w)
        delete = _choose(d, w, gain, rewards)
        info.update(checked=1, n_group=len(extra))
        if trace is not None:
            t.update(group_rows=extra, ids=ids, gain=gain)
        if 0 < delete < d:
            cols = np.sort(ids[:-delete])
    if not delete:
        cols = _restore_set(t, info)
    info.update(width=len(cols), deleted=delete)
    return cols, info
