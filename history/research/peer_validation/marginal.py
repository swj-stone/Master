"""Sampled marginal ridge gains with fixed or independently chosen width."""
import ctypes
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

from research.fast_single.selector import ROWS, _native_csr, _response
from research.lowdim.build_native import FLAGS
from research.lowdim.method import MAX_FEATURES


@lru_cache(maxsize=1)
def prepare():
    """Build the marginal kernels and link the original stratified row sampler."""
    src = Path(__file__).with_suffix(".c")
    sampler = src.parents[1] / "peer_crossover/all_peers.c"
    fingerprint = sha256(src.read_bytes() + sampler.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (src.parents[2] / "results/minpi-study/peer-validation-native"
           / f"marginal-{sys.platform}-{platform.machine()}-{fingerprint}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            raise RuntimeError("Building the marginal kernel requires a C11 compiler")
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_name(out.name + f".{os.getpid()}.tmp")
        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
        if sys.platform != "win32":
            shared.append("-fPIC")
        try:
            subprocess.run([compiler, *FLAGS, *shared, str(src), str(sampler), "-o", str(temp), "-lm"],
                           check=True)
            if not out.exists():
                os.replace(temp, out)
        finally:
            temp.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(out))
    ptr, integer, stride = ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t
    lib.sample_rows.argtypes = [ctypes.c_int64, integer, ctypes.c_uint64, ptr]
    lib.sample_rows.restype = None
    lib.narrow_marginal.argtypes = [ptr, stride, stride, integer, ptr, stride, ctypes.c_int64,
                                    integer, integer, ctypes.c_uint64, integer, ptr, ptr]
    lib.narrow_marginal.restype = integer
    common = [ptr, integer, integer, ptr, integer, ptr]
    lib.dense_marginal.argtypes = [ptr, stride, stride, integer, *common, ptr]
    lib.sparse_marginal.argtypes = [ptr, integer, ptr, integer, ptr, integer, *common]
    lib.dense_marginal.restype = lib.sparse_marginal.restype = None
    lib.wide_scores.argtypes = [ptr, integer, integer, ptr, integer, integer, ptr]
    lib.wide_scores.restype = integer
    return lib


def _wide_scores(x, rows, response, sums, classes):
    m, p = len(rows), x.shape[1]
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        x = x[rows].astype(np.float64)
        rows = np.arange(m, dtype=np.int64)
    work = np.zeros((2 + len(sums), p), dtype=np.float64)
    kernel = prepare()
    shared = rows.ctypes.data, m, p, response.ctypes.data, classes, work.ctypes.data
    is_sparse = sparse.issparse(x)
    if is_sparse:
        if not x.has_canonical_format:
            x = x.copy()
            x.sum_duplicates()
        kernel.sparse_marginal(x.data.ctypes.data, x.data.itemsize, x.indices.ctypes.data,
                               x.indices.itemsize, x.indptr.ctypes.data, x.indptr.itemsize, *shared)
    else:
        origin = np.empty(p, dtype=np.float64)
        kernel.dense_marginal(x.ctypes.data, *x.strides, x.itemsize, *shared, origin.ctypes.data)
    scores = np.empty(p, dtype=np.float64)
    status = kernel.wide_scores(work.ctypes.data, p, m, sums.ctypes.data, len(sums),
                                int(is_sparse), scores.ctypes.data)
    if status == 1:
        # Use shifted dense moments when unshifted sparse moments lose precision.
        return _wide_scores(x[rows].toarray(), np.arange(m, dtype=np.int64), response, sums, classes)
    if status:
        raise ValueError("Sampled marginal gains must be finite")
    return scores


def select_marginal(X, y, *, task, seed=1129, width=None):
    """Return original-order columns ranked by the empty-model ridge gain.

    width=None uses the same effective-width formula and reference as Single-peer,
    applied only to marginal gains. A supplied integer sets K before selection.
    """
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected a nonempty feature matrix and an aligned response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if width is not None:
        width = index(width)
        if not 1 <= width <= p:
            raise ValueError("Width must be in [1, p]")
    kernel = prepare()
    if p <= MAX_FEATURES:
        m, reference = min(n, 768), 0.
        if sparse.issparse(x):
            x = x.toarray()
        if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
            x = x.astype(np.float64)
        if task == "classification":
            labels, ids = np.unique(y, return_inverse=True)
            if len(labels) < 2:
                raise ValueError("Classification requires at least two training classes")
            response = ids.astype(np.float64)
        else:
            response = np.asarray(y, dtype=np.float64)
        cols, scores = np.empty(p, dtype=np.int64), np.empty(p)
        k = kernel.narrow_marginal(x.ctypes.data, *x.strides, x.itemsize, response.ctypes.data,
                                   response.strides[0], n, p, int(task == "classification"), int(seed),
                                   width or 0, scores.ctypes.data, cols.ctypes.data)
        if k < 1:
            raise ValueError("Sampled marginal gains must be finite")
        cols = cols[:k]
    else:
        m = min(n, ROWS)
        rows = np.arange(m, dtype=np.int64)
        if n > m:
            kernel.sample_rows(n, m, int(seed), rows.ctypes.data)
        response, sums, classes, energy = _response(y, rows, task)
        scores = _wide_scores(x, rows, response, sums, classes)
        reference = m * energy / ((m - 1) * (m + np.sqrt(m))) if m > 1 else 0.
        k = width
        if k is None:
            high = scores.max()
            k = p
            if high > 0.:
                discount = np.divide(scores, scores + reference, out=np.zeros_like(scores), where=scores > 0)
                weights = (scores / high) * discount
                k = min(p, int(np.ceil(weights.sum()**2 / (weights @ weights))))
        if k == p:
            cols = np.arange(p, dtype=np.int64)
        else:
            cutoff = np.partition(scores, p - k)[p - k]
            keep = scores > cutoff
            tied = np.flatnonzero(scores == cutoff)
            keep[tied[:k - np.count_nonzero(keep)]] = True
            cols = np.flatnonzero(keep)
    return cols, dict(rank=scores, width=k, selected_width=k, sketch_size=m, null_scale=reference)
