"""V15. Gate projection and choose among retention, exchange and deletion."""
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
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _Matrix, _matrix, _top


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("triage.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = (src, sampler, root / "joint_peer/joint.c", root / "press_peer/press.c", root / "vote_peer/vote.c",
               root / "substitute_peer/substitute.c", root / "guarded_peer/guarded.c",
               root / "consensus_peer/consensus.c", root / "residual_peer/residual.c",
               root / "fused_peer/fused.c", root / "fast_single/panel_votes.c",
               root / "bounded_peer/width.c", root / "selective_peer/kernels.c",
               root / "peer_validation/marginal.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/triage-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V15")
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
    lib.triage.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                           ptr, ptr, ct.c_double, ptr, ptr, ptr, ptr, integer]
    lib.objective.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                              ptr, ptr, ptr, integer, ptr]
    lib.decide.argtypes = [ptr, integer, integer, ct.c_int64, integer, ct.c_double,
                           ptr, ptr, ptr, ptr, ct.c_double, ct.c_double, integer, integer, ptr]
    return lib


COUNTERS = ("screened", "expanded", "proposed", "accepted", "deleted", "n_validation", "lambda_id")
MIN_EXTRA = 64
PRICE = .25
# The first four slots hold the unchanged V8 decision. The remaining
# offsets follow the native enum in triage.c.
SEARCHED, OFFERS, SCREEN, PROFILE, NCONTEXT, MASK, REGIME, TRIED, ELIGIBLE = range(4, 13)


def _benefit(lib, x, y, task, seed, rows, context, cols, q, trace):
    extra = v8.validation_rows(rows, len(y), seed)
    indices = np.concatenate((rows, extra))
    values, classes = y[indices], 0
    if task == "classification":
        labels, values = np.unique(values, return_inverse=True)
        classes = len(labels)
    values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite validation targets")
    if not classes:
        scale = np.max(np.abs(values[:ROWS]))
        if scale:
            values /= scale
    p = x.shape[1]
    removed, incoming = cols[p:p+q], cols[2*p:2*p+q]
    B = np.empty((q, q), dtype=np.float64)
    owner, native_rows, view = _matrix(x, indices)
    rc = lib.objective(ct.byref(view), native_rows.ctypes.data, ROWS, len(indices),
                       values.ctypes.data, classes, context.ctypes.data, removed.ctypes.data,
                       incoming.ctypes.data, q, B.ctypes.data)
    if rc == -1:
        raise MemoryError("Cannot allocate validation workspace")
    if rc:
        raise ValueError("Invalid local predictor or nonfinite validation loss")
    # Normalize the held-out SSE reduction by response energy around the
    # training mean. Floor it by the mean training energy for stability.
    if classes:
        a = np.bincount(values[:ROWS].astype(int), minlength=classes) / ROWS
        b = np.bincount(values[ROWS:].astype(int), minlength=classes) / len(extra)
        norm = len(extra) * max(1.-a @ a, 1.+a @ a-2.*(a @ b))
    else:
        shifted = values-values[0]
        shifted -= shifted[:ROWS].mean()
        norm = len(extra)*max(np.mean(shifted[:ROWS]**2), np.mean(shifted[ROWS:]**2))
    if trace is not None:
        trace.update(validation=extra, removed=removed.copy(), incoming=incoming.copy())
    return B, float(norm), len(extra)


def select_v15(X, y, *, task, seed=1129, fixed=False, gate=True, price=PRICE,
               ridge=0, trace=None):
    """Profile a local prediction/work surrogate. The downstream estimator stays fixed.

    fixed=True prohibits deletion. gate=False restores the V14 search.
    ridge=0 profiles three local ridge scales; 1, 2 or 3 fixes one scale.
    """
    if not (0. <= price <= 1. and ridge in (0, 1, 2, 3)):
        raise ValueError("Expected price in [0,1] and ridge in 0..3")
    if trace is not None:
        trace.clear()
    if not hasattr(X, "shape"):
        X = np.asarray(X)
    if len(X.shape) != 2 or min(X.shape) < 1:
        raise ValueError("Nonempty two-dimensional features required")
    n, p = X.shape
    if p <= MAX_FEATURES or n < ROWS + MIN_EXTRA:
        cols, info = v8.select_v8(X, y, task=task, seed=seed)
        return cols, dict(width=len(cols), sketch_size=info["sketch_size"], **dict.fromkeys(COUNTERS, 0))
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if y.shape != (n,) or task not in ("classification", "regression"):
        raise ValueError("Expected aligned targets for classification or regression")
    if p >= 2**30 or PEERS != 8 or ROWS != 384:
        raise ValueError("V15 uses eight peers, 384 sampled rows and fewer than 2^30 columns")
    lib = prepare()
    rows = np.empty(ROWS, dtype=np.int64)
    lib.sample_rows(n, ROWS, seed, rows.ctypes.data)
    target, sums, classes, energy = v4._target(lib, y, rows, task)
    owner, native_rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(3*p, dtype=np.int64)
    stats = (ct.c_int * (ELIGIBLE+1))()
    context = np.empty(PEERS + 1, dtype=np.int64)
    k = lib.triage(ct.byref(view), native_rows.ctypes.data, ROWS, p, target.ctypes.data,
                   classes, sums.ctypes.data, peers.ctypes.data, energy,
                   scores.ctypes.data, cols.ctypes.data, stats, context.ctypes.data, int(gate))
    if k == -1:
        raise MemoryError("Unable to allocate V15 moment workspace")
    if k <= 0:
        raise ValueError("Nonfinite sampled moments or residual votes")
    base, accepted, size = k, 0, 0
    if stats[2]:
        v8._check(v8.prepare(), x, y, rows, task, seed, peers, scores, cols, k, stats[2])
    elif stats[PROFILE]:
        q = stats[OFFERS]
        if q:
            B, norm, size = _benefit(lib, x, y, task, seed, rows, context, cols, q, trace)
        else:
            B, norm = None, 1.
        diag = np.empty(5) if trace is not None else None
        if trace is not None:
            trace.update(base=cols[:k].copy(), rows=rows, context=context[:stats[NCONTEXT]].copy(),
                         scores=scores[cols[:k]].copy(), energy=energy, c=max(1, classes),
                         matrix=B, norm=norm, n=n, p=p, price=price, ridge=ridge, fixed=fixed)
        k = lib.decide(cols.ctypes.data, p, base, n, max(1, classes), energy, scores.ctypes.data,
                       context.ctypes.data, stats, None if B is None else B.ctypes.data,
                       norm, price, int(fixed), int(ridge), None if diag is None else diag.ctypes.data)
        if k == -1:
            raise MemoryError("Cannot allocate candidate list")
        if k < 1:
            raise ValueError("Invalid V15 profile or nonfinite validation energy")
        accepted = stats[MASK].bit_count()
        if trace is not None:
            trace.update(mask=stats[MASK], profile_count=stats[TRIED], eligible=stats[ELIGIBLE],
                         mass=diag[0], noise=diag[1], unit_price=diag[2], risk=diag[3], credit=diag[4])
    chosen = cols[:k] if stats[3] else _top(scores, k)
    return chosen, dict(width=k, sketch_size=ROWS, screened=stats[SCREEN], expanded=stats[SEARCHED],
                        proposed=stats[OFFERS], accepted=accepted, deleted=base-k,
                        n_validation=size, lambda_id=stats[REGIME])
