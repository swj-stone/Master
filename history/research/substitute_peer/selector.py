"""V11: check local substitutability when V11 has no deletable feature."""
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
    src = Path(__file__).with_name("substitute.c")
    root = src.parents[1]
    sampler = root / "peer_crossover/all_peers.c"
    sources = (src, sampler, root / "guarded_peer/guarded.c", root / "consensus_peer/consensus.c", root / "residual_peer/residual.c",
               root / "fused_peer/fused.c", root / "fast_single/panel_votes.c",
               root / "bounded_peer/width.c", root / "selective_peer/kernels.c",
               root / "peer_validation/marginal.c")
    stamp = sha256(b"".join(f.read_bytes() for f in sources) + " ".join(FLAGS).encode())
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    out = (root.parent / "results/minpi-study/substitute-native"
           / f"{sys.platform}-{platform.machine()}-{stamp.hexdigest()[:16]}{suffix}")
    if not out.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if not compiler:
            raise RuntimeError("A C11 compiler is required for V11")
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
    lib.substitute.argtypes = [ct.POINTER(_Matrix), ptr, integer, integer, ptr, integer,
                               ptr, ptr, ct.c_double, ct.c_double, ct.c_double, ct.c_double,
                              ptr, ptr, ptr, ptr]
    lib.substitute.restype = integer
    return lib


DEFAULT_RHO = 0.8
DEFAULT_PENALTY = 1.0
DEFAULT_LIMIT = 0.10


def select_v11(X, y, *, task, seed=1129, rho=DEFAULT_RHO, penalty=DEFAULT_PENALTY,
               limit=DEFAULT_LIMIT):
    """Return sorted feature indices and the fixed-width exchange diagnostics."""
    if not (0. < rho <= 1. and 0. <= penalty < float("inf")):
        raise ValueError("Expected 0 < rho <= 1 and a finite nonnegative penalty")
    if not 0. <= limit <= 1.:
        raise ValueError("Expected a substitution limit in [0, 1]")
    x = _native_csr(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 1 or y.shape != (x.shape[0],):
        raise ValueError("Expected nonempty features and an aligned response")
    if task not in ("classification", "regression"):
        raise ValueError("Expected classification or regression")
    n, p = x.shape
    if p <= MAX_FEATURES:
        cols, info = v4._narrow(x, y, task, seed, False)
        info.update(probed=0, anchors=0, budget=0, exchanged=0, adaptive=0, anchor_ids=(),
                    updates=0, screened=0, attempted=0, replaced=0)
        return cols, info
    if p >= 2**30 or PEERS != 8 or ROWS > 384:
        raise ValueError("V11 expects eight peers, at most 384 sampled rows and fewer than 2^30 columns")
    lib = prepare()
    m = min(ROWS, n)
    rows = np.arange(m, dtype=np.int64)
    if m < n:
        lib.sample_rows(n, m, seed, rows.ctypes.data)
    target, sums, classes, energy = v4._target(lib, y, rows, task)
    x, rows, view = _matrix(x, rows)
    peers = np.random.default_rng([int(seed), 963221]).choice(p, PEERS, replace=False)
    peers = peers.astype(np.int64, copy=False)
    scores = np.empty(p, dtype=np.float64)
    cols = np.empty(p, dtype=np.int64)
    stats = (ct.c_int * 10)()
    ids = (ct.c_int64 * PEERS)()
    k = lib.substitute(ct.byref(view), rows.ctypes.data, m, p, target.ctypes.data, classes,
                       sums.ctypes.data, peers.ctypes.data, energy, rho, penalty, limit,
                       scores.ctypes.data, cols.ctypes.data, stats, ids)
    if k == -1:
        raise MemoryError("Unable to allocate V11 workspace")
    if k <= 0:
        raise ValueError("Sampled moments and residual gains must be finite")
    selected = cols[:k] if stats[5] else _top(scores, k)
    return selected, dict(width=k, sketch_size=m, probed=stats[0], anchors=stats[1],
                          budget=stats[2], exchanged=stats[3], adaptive=stats[4],
                          updates=stats[6], screened=stats[7], attempted=stats[8], replaced=stats[9],
                          anchor_ids=tuple(ids[:stats[1]]))
