"""F0 audit. Call scan(w, out) only after the proof trees have been fixed.

A single worker executes two C++ scans over the complete four-token domain.
Keep a compiled DLL across models, but never reuse weights, scores, predictions
or membership tables. The caller supplies raw weights and a fresh output folder.
"""
import atexit
import ctypes as ct
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .. import preflight
from ..phase3c import arithmetic as fp, checker, exhaustive as f0
from ..phase3d import margins


TOTAL = 64**4
PREFIX = 64**3
UPPER = margins.floor_float64("0.01")
FROZEN = Path(__file__).resolve().parents[1] / "phase3d2" / "freeze.json"
VERSION = "07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb"
_LIB = None


def _build():
    raw = FROZEN.read_bytes()
    f0.require(sha256(raw).hexdigest() == VERSION, "unknown protocol snapshot")
    frozen = json.loads(raw)
    for name in ("../phase3c/exhaustive.cpp", "../phase3c/exhaustive.py",
                 "../phase3d/margins.cpp", "../phase3d/margins.py",
                 "../phase3c/checker.py", "../phase3c/arithmetic.py"):
        f0.require(f0.digest(FROZEN.parent / name) == frozen["sources"][name],
                   f"modified source {name}")
    folder = TemporaryDirectory()
    # margins.cpp includes the unmodified phase3c/exhaustive.cpp.
    with patch.object(f0, "SRC", margins.SRC):
        lib, build = f0.build(Path(folder.name))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.margins.argtypes = [ct.c_int]+[f32]*6+[f64]
    lib.margins.restype = ct.c_int
    build.update(f0_source_sha256=f0.digest(f0.SRC), margin_driver_sha256=f0.digest(Path(margins.__file__)),
                 truth_sha256=f0.digest(Path(__file__)), snapshot_sha256=VERSION)

    def close():
        if os.name == "nt":
            import _ctypes
            _ctypes.FreeLibrary(lib._handle)
        folder.cleanup()

    atexit.register(close)
    return lib, build


def _classify(status, gap):
    """C++ has verified the binary64 target-minus-rival subtraction exactly."""
    f0.require(np.isfinite(gap).all(), "nonfinite margin")
    f0.require(np.array_equal(status == 0, gap > 0), "scan/margins sign disagreement")
    f0.require(np.all((status[gap == 0] & 2) != 0), "target tie not marked")
    f0.require(np.all((status[gap < 0] & 1) != 0), "negative margin marked correct")
    return (gap > 0) & (gap <= UPPER)


def _probe(lib, arrays, w, x, status, margin):
    q = x[3]
    index = (x[0]*64 + x[1])*64 + x[2]
    flag = np.empty(1, dtype=np.uint8)
    logits = np.empty(64, dtype=np.float32)
    f0.require(lib.scan(q, index, 1, *arrays, flag, logits) == 0, "single F0 scan")
    old = preflight.forward(w, x)
    y = fp.forward(w, x)
    f0.require(old == y and np.array_equal(f0.as_f32(y), logits), "full logit probe")
    m = max(x)
    j = max((j for j in range(64) if j != m), key=y.__getitem__)
    exact = Fraction(y[m]-y[j], fp.ONE)
    pred = y.index(max(y))
    expected = int(pred != m) + 2*int(y.count(y[pred]) > 1)
    f0.require(expected == int(flag[0]) == int(status), "probe status mismatch")
    f0.require(exact == Fraction(float(margin)), "probe margin mismatch")
    return dict(x=list(x), target=m, rival=j, pred=pred, status=expected, gap=str(exact))


def _persist(path, data):
    with path.open("xb") as file:
        np.save(file, data, allow_pickle=False)
    check = np.load(path, allow_pickle=False)
    f0.require(check.dtype == np.dtype("<u4") and np.array_equal(data, check), "bad ID archive")
    return f0.digest(path)


def scan(w, out):
    """Full single-thread F0, fail.npy and low.npy are sorted C-order uint32 IDs."""
    global _LIB
    start = perf_counter()
    out = Path(out)
    fail_path, low_path = out/"fail.npy", out/"low.npy"
    if not out.is_dir() or fail_path.exists() or low_path.exists():
        raise FileExistsError("F0 requires a model directory without previous ID archives")
    f0.require(checker.validate(w) == (4,64,32), "wrong model dimensions")
    cold = _LIB is None
    if cold:
        _LIB = _build()
    lib, build = _LIB
    compiled = perf_counter()
    arrays, audit = f0.tables(lib, w)
    ready = perf_counter()
    status = np.empty((64, PREFIX), np.uint8)
    is_low = np.empty_like(status, dtype=bool)
    gap = np.empty(PREFIX, np.float64)
    logits = np.empty(64, np.float32)
    coords = list(product(range(2), repeat=4))
    coords.extend([(63,63,63,63),(63,2,1,0),(17,37,59,5),(13,21,11,23),(34,27,35,8)])
    probes = []
    closest = None
    timings = dict(status=0.0, margins=0.0)
    for q in range(64):
        t0 = perf_counter()
        code = lib.scan(q,0,PREFIX,*arrays,status[q],logits)
        t1 = perf_counter()
        f0.require(code == 0, f"F0 q={q}, status {code}")
        code = lib.margins(q,*arrays,gap)
        t2 = perf_counter()
        f0.require(code == 0, f"F0 margins q={q}, status {code}")
        timings["status"] += t1-t0
        timings["margins"] += t2-t1
        is_low[q] = _classify(status[q],gap)
        index = int(np.argmin(np.abs(gap)))
        item = abs(float(gap[index])), index, q, float(gap[index])
        if closest is None or item < closest:
            closest = item
        for x in coords:
            if q == x[3]:
                i = (x[0]*64+x[1])*64+x[2]
                probes.append(_probe(lib,arrays,w,x,status[q,i],gap[i]))
    _,i,q,value = closest
    x = (i//4096, i//64%64, i%64, q)
    audit["closest_to_zero"] = _probe(lib,arrays,w,x,status[q,i],value)
    audit["logit_probes"] = probes
    audit["full_logits_compared"] = (len(probes)+1)*64
    counts = np.bincount(status.ravel(), minlength=4).tolist()
    f0.require(len(counts)==4 and sum(counts)==TOTAL, "status census")
    # The nested scan writes [q,prefix]. q is the least-significant base-64 digit.
    fail_ids = np.flatnonzero(status.T).astype("<u4")
    low_ids = np.flatnonzero(is_low.T).astype("<u4")
    f0.require(len(fail_ids)+counts[0] == TOTAL and len(low_ids)<=counts[0], "count mismatch")
    scanned = perf_counter()
    fail_sha = _persist(fail_path,fail_ids)
    low_sha = _persist(low_path,low_ids)
    return dict(total=TOTAL, strict=counts[0], failed=len(fail_ids), low=len(low_ids),
                ties=counts[2]+counts[3], correct=counts[0]+counts[2],
                status_counts=dict(strict=counts[0], wrong_unique=counts[1],
                                   correct_tie=counts[2], wrong_tie=counts[3]),
                graph=checker.GRAPH, fail_sha256=fail_sha, low_sha256=low_sha,
                id_format="C-order uint32 little-endian sorted", low_interval="(0,1/100]",
                weight_sha256=sha256(json.dumps(w,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest(),
                workers=1, build=build, cold_dll=cold, audit=audit, compile_s=compiled-start,
                preparation_s=ready-compiled, scan_s=scanned-ready, timing_breakdown=timings,
                seconds=perf_counter()-start)
