"""Fixed-width peer discovery and its matched identity-permutation control."""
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

from research.fast_single.selector import PEERS, ROWS, _native_csr, select_fast
from research.fused_peer import selector as baseline
from research.lowdim.build_native import FLAGS
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _Matrix, _matrix, _top, _width


FIELDS = ("considered", "verified", "accepted", "exchanged", "bounded")


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("discover.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = [src, sampler, root / "selective_peer/kernels.c", root / "peer_validation/marginal.c"]
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/adaptive-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is needed for peer discovery")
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
    lib.discover.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                             ptr, ct.c_double, ct.c_uint64, integer, ptr, ptr, integer, ptr]
    lib.discover.restype = integer
    return lib


def _select(X, y, task, seed, control):
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected nonempty features and an aligned response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if p >= 2**27 or PEERS != 8:
        raise ValueError("The peer counters require fewer than 2^27 columns and eight peers")
    wide = p > MAX_FEATURES
    m = min(ROWS if wide else 768, n)
    kernel = baseline.prepare()
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        kernel.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = baseline._target(kernel, y, rows, task)
    if not wide:
        original, info = select_fast(x, y, task=task, seed=seed)
        scores = info["rank"]
        k, _ = _width(scores, m, m, 0., 0)
        cols = original if k == len(original) else _top(scores, k)
        cols = np.array(cols, dtype=np.int64, copy=True)
    # Keep the owner of all native buffers alive through both calls.
    x, rows, view = _matrix(x, rows)
    common = (ct.byref(view), rows.ctypes.data, m, p, target.ctypes.data, classes, sums.ctypes.data)
    if wide:
        # Retain V4's selected boundary scores in memory. Unselected upper
        # bounds are never used as actual scores in a proposed exchange.
        peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
        peers = peers.astype(np.int64, copy=False)
        scores = np.empty(p, dtype=np.float64)
        cols = np.empty(p, dtype=np.int64)
        flags = (ct.c_int * 2)()
        k = kernel.fused(*common, peers.ctypes.data, energy, False, scores.ctypes.data,
                         cols.ctypes.data, flags)
        if k == -1:
            raise MemoryError("Unable to allocate V4 workspace")
        if k <= 0:
            raise ValueError("Sampled inputs must have finite moments and gains")
        cols = cols[:k] if flags[1] else _top(scores, k)

    stats = (ct.c_int * len(FIELDS))()
    if 2 <= k < p and energy > 0.:
        code = prepare().discover(*common, energy, seed, control, scores.ctypes.data,
                                  cols.ctypes.data, k, stats)
        if code == -1:
            raise MemoryError("Unable to allocate peer discovery workspace")
        if code:
            raise ValueError("Unsupported sketch dimensions")
    return cols, dict(width=k, sketch_size=m, **dict(zip(FIELDS, stats)))


def select_v5(X, y, *, task, seed=1129):
    """Find local peers and admit qualifying pairs at V4's training-only width."""
    return _select(X, y, task, seed, False)


def select_random_peer(X, y, *, task, seed=1129):
    """Use the same proposal graph but randomize identities within support strata."""
    return _select(X, y, task, seed, True)
