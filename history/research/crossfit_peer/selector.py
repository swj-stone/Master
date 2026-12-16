"""Single-peer V8. Two-way held-out checks of residual vote proposals."""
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

from research.fast_single.selector import PEERS, ROWS, _native_csr
from research.fused_peer import selector as v4
from research.lowdim.build_native import FLAGS
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _Matrix, _matrix, _top


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("crossfit.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = (src, sampler, root / "residual_peer/residual.c",
               root / "fused_peer/fused.c", root / "fast_single/panel_votes.c",
               root / "bounded_peer/width.c", root / "selective_peer/kernels.c",
               root / "peer_validation/marginal.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/crossfit-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V8")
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
    lib.propose.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                            ptr, ptr, ct.c_double, ptr, ptr, ptr]
    lib.propose.restype = integer
    lib.validate_swaps.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, integer,
                                   ptr, integer, ptr, ptr, ptr, integer, integer]
    lib.validate_swaps.restype = integer
    return lib


MIN_CHECK = 32
SALT = 0x71DE2C7405AB3F91


def validation_rows(rows, n, seed):
    """Stratify over the ordered complement of sorted discovery rows in O(m) space."""
    size = min(ROWS, n - len(rows))
    offsets = np.empty(size, dtype=np.int64)
    if size:
        prepare().sample_rows(n - len(rows), size, int(seed) ^ SALT, offsets.ctypes.data)
        # rows[i]-i is the number of eligible rows before the i-th excluded row.
        skips = np.searchsorted(rows - np.arange(len(rows)), offsets, side="right")
        offsets += skips
    return offsets


def _check(lib, x, y, rows, task, seed, peers, scores, cols, k, proposed):
    extra = validation_rows(rows, len(y), seed)
    indices = np.concatenate((rows, extra))
    values = y[indices]
    classes = 0
    if task == "classification":
        labels, values = np.unique(values, return_inverse=True)
        classes = len(labels)
    values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite check targets")
    if not classes:
        # A common positive multiplier cancels from both loss comparisons.
        scale = np.max(np.abs(values))
        if scale:
            values /= scale
    owner, native_rows, view = _matrix(x, indices)
    accepted = lib.validate_swaps(ct.byref(view), native_rows.ctypes.data, len(rows),
                                  len(indices), x.shape[1], values.ctypes.data, classes,
                                  peers.ctypes.data, scores.ctypes.data, cols.ctypes.data,
                                  k, proposed)
    if accepted == -1:
        raise MemoryError("Unable to allocate cross-validation workspace")
    if accepted < 0:
        raise ValueError("Invalid exchange proposal or nonfinite validation calculation")
    return accepted, len(extra)


def select_v8(X, y, *, task, seed=1129):
    """Keep V4's width and require validation in both directions for each change."""
    if not hasattr(X, "shape"):
        X = np.asarray(X)
    if len(X.shape) != 2 or min(X.shape) < 1:
        raise ValueError("Expected nonempty two-dimensional features")
    n, p = X.shape
    if p <= MAX_FEATURES or n < ROWS + MIN_CHECK:
        chosen, info = v4.select_v4(X, y, task=task, seed=seed)
        info.update(proposed=0, checked=0, accepted=0, rejected=0, n_validation=0)
        return chosen, info
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if y.shape != (n,) or task not in ("classification", "regression"):
        raise ValueError("Expected aligned targets for classification or regression")
    if p >= 2**30 or PEERS != 8 or ROWS != 384:
        raise ValueError("V8 expects eight peers, 384 sampled rows and fewer than 2^30 columns")
    lib = prepare()
    rows = np.empty(ROWS, dtype=np.int64)
    lib.sample_rows(n, ROWS, seed, rows.ctypes.data)
    target, sums, classes, energy = v4._target(lib, y, rows, task)
    owner, native_rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(2*p, dtype=np.int64)
    stats = (ct.c_int * 4)()
    k = lib.propose(ct.byref(view), native_rows.ctypes.data, ROWS, p, target.ctypes.data,
                    classes, sums.ctypes.data, peers.ctypes.data, energy,
                    scores.ctypes.data, cols.ctypes.data, stats)
    if k == -1:
        raise MemoryError("Unable to allocate residual vote workspace")
    if k <= 0:
        raise ValueError("Nonfinite sampled moments or residual votes")
    proposed, accepted, size = stats[2], 0, 0
    if proposed:
        accepted, size = _check(lib, x, y, rows, task, seed, peers, scores, cols, k, proposed)
    selected = cols[:k] if stats[3] else _top(scores, k)
    return selected, dict(width=k, sketch_size=ROWS, proposed=proposed, checked=proposed,
                          accepted=accepted, rejected=proposed-accepted, n_validation=size)
