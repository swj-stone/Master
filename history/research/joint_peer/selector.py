"""V14. V8 plus joint evaluation of conditional exchange proposals."""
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
    src = Path(__file__).with_name("joint.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = (src, sampler, root / "press_peer/press.c", root / "vote_peer/vote.c",
               root / "substitute_peer/substitute.c", root / "guarded_peer/guarded.c",
               root / "consensus_peer/consensus.c", root / "residual_peer/residual.c",
               root / "fused_peer/fused.c", root / "fast_single/panel_votes.c",
               root / "bounded_peer/width.c", root / "selective_peer/kernels.c",
               root / "peer_validation/marginal.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/joint-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V14")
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
    lib.propose_joint.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                                  ptr, ptr, ct.c_double, ptr, ptr, ptr, ptr]
    lib.objective.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                              ptr, ptr, ptr, integer, ptr]
    lib.maximize.argtypes = [ptr, integer, integer, ptr]
    return lib


COUNTERS = ("proposed", "accepted", "expanded", "pruned", "n_validation", "base_swaps")
MIN_EXTRA = 64


def optimize(matrix, prune=True):
    """Choose a subset of at most eight pairs, preferring the lowest mask on ties."""
    B = np.ascontiguousarray(matrix, dtype=np.float64)
    if not (B.ndim == 2 and 1 <= len(B) <= PEERS and B.shape == (len(B), len(B)) and
            np.array_equal(B, B.T) and np.isfinite(B).all()):
        raise ValueError("A finite symmetric matrix of size 1 to 8 is required")
    skipped = ct.c_int()
    mask = prepare().maximize(B.ctypes.data, len(B), int(prune), ct.byref(skipped))
    return mask, skipped.value


def _joint(lib, x, y, task, seed, rows, context, cols, k, q, joint, prune, trace):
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
    skipped = ct.c_int()
    if joint:
        mask = lib.maximize(B.ctypes.data, q, int(prune), ct.byref(skipped))
    else:
        mask = sum(1 << i for i in range(q) if B[i, i] > 0.)
    if trace is not None:
        trace.update(rows=rows, validation=extra, base=cols[:k].copy(),
                     context=context[:context[-1]].copy(), removed=removed.copy(),
                     incoming=incoming.copy(), matrix=B, mask=mask)
    if mask:
        slots = np.searchsorted(cols[:k], removed)
        for i in range(q):
            if mask & (1 << i):
                cols[slots[i]] = incoming[i]
        cols[:k].sort()
    return mask.bit_count(), skipped.value, len(extra)


def select_v14(X, y, *, task, seed=1129, joint=True, prune=True, trace=None):
    """Keep V8 unchanged on its existing exchange path. Expand inactive cases only."""
    if trace is not None:
        trace.clear()
    if not hasattr(X, "shape"):
        X = np.asarray(X)
    if len(X.shape) != 2 or min(X.shape) < 1:
        raise ValueError("Nonempty two-dimensional features required")
    n, p = X.shape
    if p <= MAX_FEATURES or n < ROWS + MIN_EXTRA:
        cols, info = v8.select_v8(X, y, task=task, seed=seed)
        base = info["accepted"]
        info.update(dict.fromkeys(COUNTERS, 0))
        info["base_swaps"] = base
        return cols, info
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if y.shape != (n,) or task not in ("classification", "regression"):
        raise ValueError("Expected aligned targets for classification or regression")
    if p >= 2**30 or PEERS != 8 or ROWS != 384:
        raise ValueError("V14 uses eight peers, 384 sampled rows and fewer than 2^30 columns")
    lib = prepare()
    rows = np.empty(ROWS, dtype=np.int64)
    lib.sample_rows(n, ROWS, seed, rows.ctypes.data)
    target, sums, classes, energy = v4._target(lib, y, rows, task)
    owner, native_rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(3*p, dtype=np.int64)
    stats = (ct.c_int * 6)()
    context = np.empty(PEERS + 1, dtype=np.int64)
    k = lib.propose_joint(ct.byref(view), native_rows.ctypes.data, ROWS, p, target.ctypes.data,
                          classes, sums.ctypes.data, peers.ctypes.data, energy,
                          scores.ctypes.data, cols.ctypes.data, stats, context.ctypes.data)
    if k == -1:
        raise MemoryError("Unable to allocate V14 moment workspace")
    if k <= 0:
        raise ValueError("Nonfinite sampled moments or residual votes")
    base_swaps = accepted = pruned = size = 0
    q = stats[5]
    if stats[2]:
        base_swaps, _ = v8._check(v8.prepare(), x, y, rows, task, seed, peers, scores,
                                   cols, k, stats[2])
    elif q:
        accepted, pruned, size = _joint(lib, x, y, task, seed, rows, context, cols,
                                        k, q, joint, prune, trace)
    chosen = cols[:k] if stats[3] else _top(scores, k)
    return chosen, dict(width=k, sketch_size=ROWS, proposed=q, accepted=accepted,
                        expanded=stats[4], pruned=pruned, n_validation=size, base_swaps=base_swaps)
