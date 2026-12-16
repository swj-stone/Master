"""Fused V3-equivalent selection and a fixed-width conditional-excess experiment."""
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


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("fused.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = [src, sampler, root / "fast_single/panel_votes.c", root / "bounded_peer/width.c",
               root / "selective_peer/kernels.c", root / "peer_validation/marginal.c"]
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/fused-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is needed for Single-peer V4")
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
    lib.compact_labels.argtypes = [ptr, integer, ptr]
    lib.compact_labels.restype = integer
    lib.fused.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer, ptr,
                          ptr, ct.c_double, integer, ptr, ptr, ptr]
    lib.fused.restype = integer
    return lib


def _target(kernel, y, rows, task):
    if task == "classification" and y.dtype.kind in "biuf" and y.dtype.itemsize <= 8:
        target = y[rows].astype(np.float64, copy=False)
        sums = np.empty(min(len(rows), 256), dtype=np.float64)
        classes = kernel.compact_labels(target.ctypes.data, len(rows), sums.ctypes.data)
        if classes:
            sums = sums[:classes]
            return target, sums, classes, len(rows) - (sums @ sums) / len(rows)
    return _response(y, rows, task)


def _narrow(x, y, task, seed, contrast):
    cols, info = select_fast(x, y, task=task, seed=seed)
    m, scores = info["sketch_size"], info["rank"]
    k, _ = _width(scores, m, m, 0., 0)
    if contrast and k < len(scores):
        g, d = info["tier_scores"]
        excess = np.maximum(d-g, 0.)
        scores += excess * np.divide(excess, d, out=np.zeros_like(d), where=d>0)
        cols = _top(scores, k)
    elif k != len(cols):
        cols = _top(scores, k)
    return cols, dict(width=k, sketch_size=m, certified=0)


def _select(X, y, task, seed, contrast):
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected nonempty features and an aligned one-dimensional response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if p <= MAX_FEATURES:
        return _narrow(x, y, task, seed, contrast)
    if p >= 2**30 or PEERS != 8:
        raise ValueError("The fused kernel needs eight peers and fewer than 2^30 columns")
    kernel = prepare()
    m = min(ROWS, n)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        kernel.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = _target(kernel, y, rows, task)
    x, rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(p, dtype=np.int64)
    stats = (ct.c_int * 2)()
    k = kernel.fused(ct.byref(view), rows.ctypes.data, m, p, target.ctypes.data,
                     classes, sums.ctypes.data, peers.ctypes.data, energy, contrast,
                     scores.ctypes.data, cols.ctypes.data, stats)
    if k == -1:
        raise MemoryError("Unable to allocate fused peer workspace")
    if k <= 0:
        raise ValueError("Sampled inputs must have finite second moments and gains")
    support = cols[:k] if stats[1] else _top(scores, k)
    return support, dict(width=k, sketch_size=m, certified=stats[0])


def select_v4(X, y, *, task, seed=1129):
    """Compute V3 support with a fused moment scan and a native top-K partition."""
    return _select(X, y, task, seed, False)


def select_contrast(X, y, *, task, seed=1129):
    """At V3's adaptive width, partially credit positive conditional excess."""
    return _select(X, y, task, seed, True)
