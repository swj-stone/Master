"""V1 adaptive width with V2 numerical safeguards and adaptive tail pruning."""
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

from research.fast_single.selector import PEERS, ROWS, _native_csr, _response, select_fast
from research.lowdim.build_native import FLAGS
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _Matrix, _matrix, _top, _width


FIELDS = ("evaluated", "positive", "k_lo", "k_hi", "resolved", "skipped", "zero")


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("width.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = [src, sampler, root / "selective_peer/kernels.c", root / "peer_validation/marginal.c"]
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/bounded-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is needed for Single-peer V3")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
        if sys.platform != "win32":
            shared.append("-fPIC")
        try:
            subprocess.run([compiler, *FLAGS, *shared, str(src), str(sampler),
                            "-o", str(tmp), "-lm"], check=True)
            if not out.exists():
                os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(out))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.sample_rows.argtypes = [ct.c_int64, integer, ct.c_uint64, ptr]
    lib.sample_rows.restype = None
    lib.adaptive.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer, ptr,
                             ptr, integer, ct.c_double, integer, ptr, ptr]
    lib.adaptive.restype = integer
    return lib


def _narrow(x, y, task, seed):
    # The original small-table kernel already produces all votes in one pass.
    cols, info = select_fast(x, y, task=task, seed=seed)
    m, scores = info["sketch_size"], info["rank"]
    p = len(scores)
    k, count = _width(scores, m, m, 0., 0)
    if k != len(cols) or count == 0:
        cols = _top(scores, k)
    return cols, dict(width=k, sketch_size=m, positive=count, zero=p-count,
                      evaluated=p if p > 1 else 0, k_lo=k, k_hi=k, resolved=0, skipped=0)


def _select(X, y, task, seed, prune):
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected nonempty features and an aligned one-dimensional response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if p <= MAX_FEATURES:
        return _narrow(x, y, task, seed)
    kernel = prepare()
    m = min(ROWS, n)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        kernel.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = _response(y, rows, task)
    x, rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    counts = (ct.c_int * len(FIELDS))()
    k = kernel.adaptive(ct.byref(view), rows.ctypes.data, m, p, target.ctypes.data,
                        classes, sums.ctypes.data, peers.ctypes.data, PEERS, energy,
                        prune, scores.ctypes.data, counts)
    if k == -1:
        raise MemoryError("Unable to allocate peer workspace")
    if k <= 0:
        raise ValueError("Sampled inputs must have finite second moments and gains")
    info = dict(zip(FIELDS, counts))
    if not info["k_lo"] <= k <= info["k_hi"]:
        raise ArithmeticError("Complete width fell outside its certified interval")
    return _top(scores, k), dict(width=k, sketch_size=m, **info)


def select_v3(X, y, *, task, seed=1129):
    """Return V1-style adaptive support, skipping only certified tail columns."""
    return _select(X, y, task, seed, True)


def select_unpruned(X, y, *, task, seed=1129):
    """Stable adaptive reference with all conditional gain computations."""
    return _select(X, y, task, seed, False)
