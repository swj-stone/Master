"""Single-peer V2. Fix the marginal width before any wide-panel products.

The complete and selective paths share arithmetic and tie breaking. A skipped
column has a certified membership decision, not an estimated peer score.
"""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from operator import index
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
from research.peer_validation import marginal


class _Matrix(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p), ("row_step", ct.c_ssize_t), ("col_step", ct.c_ssize_t),
        ("indices", ct.c_void_p), ("indptr", ct.c_void_p), ("item_size", ct.c_int),
        ("index_size", ct.c_int), ("ptr_size", ct.c_int),
    ]


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("kernels.c")
    sampler = src.parents[1] / "peer_crossover/all_peers.c"
    moments = Path(marginal.__file__).with_suffix(".c")
    fingerprint = sha256(src.read_bytes() + sampler.read_bytes() + moments.read_bytes()
                         + " ".join(FLAGS).encode()).hexdigest()[:16]
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (src.parents[2] / "results/minpi-study/selective-native"
           / f"bounds-{sys.platform}-{platform.machine()}-{fingerprint}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            raise RuntimeError("Building the V2 kernel requires a C11 compiler")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
        if sys.platform != "win32":
            shared.append("-fPIC")
        try:
            subprocess.run([compiler, *FLAGS, *shared, str(src), str(sampler), "-o", str(tmp), "-lm"],
                           check=True)
            if not out.exists():
                os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(out))
    ptr, integer = ct.c_void_p, ct.c_int
    args = [ct.POINTER(_Matrix), ptr, integer, integer]
    lib.sample_rows.argtypes = [ct.c_int64, integer, ct.c_uint64, ptr]
    lib.sample_rows.restype = None
    lib.moments.argtypes = [*args, ptr, integer, ptr, ptr, ptr]
    lib.choose_width.argtypes = [ptr, integer, ct.c_double, ct.c_double, integer, ct.POINTER(integer)]
    lib.screen.argtypes = [ptr, integer, ptr, integer, ct.c_double, ct.c_double, ct.c_double, ptr]
    lib.conditional.argtypes = [*args, integer, ptr, ptr, integer, ptr, integer, ptr]
    return lib


def _top(scores, k):
    if k == scores.size:
        return np.arange(k, dtype=np.int64)
    cutoff = np.partition(scores, scores.size-k)[scores.size-k]
    keep = scores > cutoff
    ties = np.flatnonzero(scores == cutoff)
    keep[ties[:k - np.count_nonzero(keep)]] = True
    return np.flatnonzero(keep)


def _width(gain, m, energy, reference, fixed):
    # Reject only dot products at the scale of accumulation noise. A response
    # with zero energy (e.g. a missing sampled class) has exactly zero gain.
    if energy == 0.:
        gain.fill(0.)
    floor = (32 * m * np.finfo(float).eps)**2 * max(1., energy)
    positive = ct.c_int()
    k = prepare().choose_width(gain.ctypes.data, len(gain), floor, reference, fixed,
                               ct.byref(positive))
    if k < 1:
        raise ValueError("Marginal gains must be finite")
    return k, positive.value


def _narrow(x, y, task, seed, peers, fixed):
    # Keep the fused, single-pass V1 kernel for at most 32 features.
    if peers:
        _, info = select_fast(x, y, task=task, seed=seed)
        gain = info["tier_scores"][0]
    else:
        _, info = marginal.select_marginal(x, y, task=task, seed=seed, width=fixed or 1)
        gain = info["rank"]
    m = info["sketch_size"]
    k, positive = _width(gain, m, m, 0., fixed)
    scores = np.minimum(gain, info["rank"]) if peers else gain
    return _top(scores, k), dict(width=k, positive=positive, sketch_size=m,
                                 evaluated=len(gain) if peers and len(gain)>1 else 0)


def _matrix(x, rows):
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        x = x[rows].astype(np.float64)
        rows = np.arange(len(rows), dtype=np.int64)
    if sparse.issparse(x):
        if not x.has_canonical_format:
            x = x.copy()
            x.sum_duplicates()
        view = _Matrix(x.data.ctypes.data, 0, 0, x.indices.ctypes.data, x.indptr.ctypes.data,
                       x.data.itemsize, x.indices.itemsize, x.indptr.itemsize)
    else:
        view = _Matrix(x.ctypes.data, *x.strides, None, None, x.itemsize, 0, 0)
    # Retain the owning matrix for the entire native call sequence.
    return x, rows, view


def _undecided(gain, peers, k):
    # Monotonicity of the common lower bound lets us screen using one partition.
    cut = len(gain) - k
    ordered = np.partition(gain, (cut-1, cut))
    guard = 1.e-9 * max(1., gain.max())
    ids = np.empty(len(gain), dtype=np.int64)
    n = prepare().screen(gain.ctypes.data, len(gain), peers.ctypes.data, len(peers),
                         ordered[cut], ordered[cut-1], guard, ids.ctypes.data)
    if n < 0:
        raise ValueError("Expected a peer panel of size 1 to 8")
    return ids[:n]


def _select(X, y, task, seed, mode, width=None):
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected a nonempty matrix and an aligned response")
    if task not in ("regression", "classification"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    fixed = 0 if width is None else index(width)
    if width is not None and not 1 <= fixed <= p:
        raise ValueError("Width must be in [1, p]")
    if p <= MAX_FEATURES:
        return _narrow(x, y, task, seed, mode != "marginal", fixed)

    kernel = prepare()
    m = min(ROWS, n)
    rows = np.arange(m, dtype=np.int64)
    if n > m:
        kernel.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = _response(y, rows, task)
    x, rows, matrix = _matrix(x, rows)
    c = len(sums)
    work = np.zeros((3+c, p), dtype=np.float64)
    scores = np.empty(p, dtype=np.float64)
    args = (ct.byref(matrix), rows.ctypes.data, m, p)
    if kernel.moments(*args, target.ctypes.data, classes, sums.ctypes.data,
                      work.ctypes.data, scores.ctypes.data):
        raise ValueError("Sampled features have nonfinite second moments")
    reference = m*energy/((m-1)*(m+np.sqrt(m))) if m>1 else 0.
    k, positive = _width(scores, m, energy, reference, fixed)
    evaluated = 0
    if mode != "marginal" and k < p:
        rng = np.random.default_rng([int(seed), 963221])
        peers = rng.choice(p, PEERS, replace=False).astype(np.int64, copy=False)
        ids = _undecided(scores, peers, k) if mode == "selective" else np.arange(p, dtype=np.int64)
        evaluated = len(ids)
        if evaluated:
            status = kernel.conditional(*args, c, work.ctypes.data, peers.ctypes.data, PEERS,
                                        ids.ctypes.data, evaluated, scores.ctypes.data)
            if status == -1:
                raise MemoryError("Unable to allocate conditional gain workspace")
            if status:
                raise ValueError("Nonfinite conditional gain")
    # Certified columns can retain their upper bounds for top-K extraction:
    # every certified loser remains below K lower bounds even at its upper bound.
    return _top(scores, k), dict(width=k, positive=positive, evaluated=evaluated, sketch_size=m)


def select_v2(X, y, *, task, seed=1129):
    """Select at the marginal width, screening wide columns before peer products."""
    return _select(X, y, task, seed, "selective")


def select_unpruned(X, y, *, task, seed=1129):
    """Same marginal width, row sample, panel and scoring, without screening."""
    return _select(X, y, task, seed, "unpruned")


def select_marginal(X, y, *, task, seed=1129, width=None):
    """Use only marginal gains at a supplied or independently computed width."""
    return _select(X, y, task, seed, "marginal", width)
