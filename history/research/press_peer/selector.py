"""V13. PRESS screening of V12 and additional wide-table proposals."""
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

from research.crossfit_peer.selector import validation_rows
from research.fast_single.selector import PEERS, ROWS, _native_csr
from research.fused_peer import selector as v4
from research.lowdim.build_native import FLAGS
from research.lowdim.method import MAX_FEATURES
from research.selective_peer.selector import _Matrix, _matrix, _top


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).with_name("press.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = (src, sampler, root / "vote_peer/vote.c",
               root / "substitute_peer/substitute.c", root / "guarded_peer/guarded.c",
               root / "consensus_peer/consensus.c", root / "residual_peer/residual.c",
               root / "fused_peer/fused.c", root / "fast_single/panel_votes.c",
               root / "bounded_peer/width.c", root / "selective_peer/kernels.c",
               root / "peer_validation/marginal.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/press-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V13")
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
    lib.discover.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                             ptr, ptr, ct.c_double, integer, integer, ptr, ptr, ptr, ptr]
    lib.discover.restype = integer
    lib.press.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer, ptr,
                          ptr, integer, ptr, integer, ct.c_double, ptr]
    lib.press.restype = integer
    return lib


DEFAULT_Z = 0.0  # Both PRESS improvements must be strictly positive (development grid).
DEFAULT_CAP = 8
DEFAULT_WIDE = 1024
MIN_EXTRA = 64
COUNTERS = ("proposed", "accepted", "wide", "generated", "n_validation", "fresh", "base_swaps")


def select_v13(X, y, *, task, seed=1129, margin=DEFAULT_Z, wide=DEFAULT_WIDE, cap=DEFAULT_CAP,
               trace=None, reuse=False):
    """Filter fixed-width pairs with PRESS. Set wide=0 for the V12-only proposal ablation."""
    if not (0 <= margin < float("inf") and isinstance(cap, (int, np.integer)) and 1 <= cap <= 32
            and isinstance(wide, (int, np.integer)) and 0 <= wide < 2**30):
        raise ValueError("Expected a nonnegative margin and width threshold, and cap in 1..32")
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected nonempty features and an aligned response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if p <= MAX_FEATURES:
        cols, info = v4._narrow(x, y, task, seed, False)
        info.update(dict.fromkeys(COUNTERS, 0))
        return cols, info
    if p >= 2**30 or PEERS != 8 or ROWS != 384:
        raise ValueError("V13 uses eight peers, up to 384 sketch rows and fewer than 2^30 columns")
    lib = prepare()
    m = min(ROWS, n)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        lib.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = v4._target(lib, y, rows, task)
    owner, native_rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(4*p, dtype=np.int64)
    stats = (ct.c_int * len(COUNTERS))()
    context = np.zeros(PEERS+1, dtype=np.int64)
    k = lib.discover(ct.byref(view), native_rows.ctypes.data, m, p, target.ctypes.data, classes,
                     sums.ctypes.data, peers.ctypes.data, energy, int(wide), int(cap),
                     scores.ctypes.data, cols.ctypes.data, stats, context.ctypes.data)
    if k == -1:
        raise MemoryError("Unable to allocate V13 workspace")
    if k < -3:
        k = -3-k
        cols[:k] = _top(scores, k)
    if k <= 0:
        raise ValueError("Nonfinite sampled moments or residual gains")
    count = stats[0]
    if count:
        fresh = n-m >= MIN_EXTRA and not reuse
        checked = validation_rows(rows, n, seed) if fresh else rows
        if fresh:
            target, sums, classes, _ = v4._target(lib, y, checked, task)
            owner, native_rows, view = _matrix(x, checked)
        details = np.empty((count, 4), dtype=float) if trace is not None else None
        accepted = lib.press(ct.byref(view), native_rows.ctypes.data, len(checked), p,
                             target.ctypes.data, classes, sums.ctypes.data, cols.ctypes.data, k,
                             context.ctypes.data, count, margin, None if details is None else details.ctypes.data)
        if accepted == -1:
            raise MemoryError("Unable to allocate PRESS workspace")
        if not 0 <= accepted <= count:
            raise ValueError("Invalid PRESS loss or proposal")
        stats[1], stats[4], stats[5] = accepted, len(checked), int(fresh)
        if trace is not None:
            trace.update(rows=rows, validation=checked, base=cols[p:p+k].copy(), context=context[:context[-1]],
                         removed=cols[2*p:2*p+count], incoming=cols[3*p:3*p+count], diagnostics=details)
    return cols[:k].copy(), dict(width=k, sketch_size=m, **dict(zip(COUNTERS, stats)))
