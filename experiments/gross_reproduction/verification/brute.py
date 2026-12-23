"""Independent Max-of-4 enumeration. See brute.md for count and timing semantics."""
import ctypes as ct
import hashlib
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import psutil


@cache
def _kernel():
    source = Path(__file__).with_suffix(".cpp").resolve()
    compiler = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-shared"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC"]
    # Use only instructions supported by the current host. The portable scalar
    # tail also covers the small non-multiples of 16 used in tests.
    if np.core._multiarray_umath.__cpu_features__.get("AVX2", False):
        flags.append("-mavx2")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    meta = dict(compiler=version, flags=flags, machine=platform.machine(),
                cpp_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    key = hashlib.sha256(repr(meta).encode()).hexdigest()[:16]
    ext = ".dll" if os.name == "nt" else ".so"
    binary = source.with_name(f"brute_{key}{ext}")
    if not binary.exists():
        tmp = binary.with_suffix(f".{os.getpid()}.partial")
        subprocess.run([compiler, *flags, str(source), "-o", str(tmp)], check=True)
        tmp.replace(binary)
    meta["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    kernel = ct.CDLL(str(binary)).enumerate4
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ct.c_int, ct.c_int] + [array(np.float64)]*3 + [array(np.uint8)]*2 + [array(np.int32)]*2
    kernel.restype = None
    return kernel, meta


def _checked(w):
    w = {k: np.asarray(w[k], dtype=np.float64) for k in "EPQKVOU"}
    v, d = w["E"].shape
    if not (2 <= v <= 64 and d > 0):
        raise ValueError("Max-of-4 only, 2 <= vocabulary <= 64")
    sizes = dict(E=(v, d), P=(4, d), U=(d, v), **dict.fromkeys("QKVO", (d, d)))
    for k, a in w.items():
        if a.shape != sizes[k] or not np.isfinite(a).all():
            raise ValueError(f"invalid weight {k}")
    return w


def _tables(w):
    x = w["P"][:, None, :] + w["E"][None, :, :]
    query = x[-1] @ w["Q"]
    key = x @ w["K"]
    scores = (query @ key.transpose(0, 2, 1)).transpose(1, 0, 2) / math.sqrt(query.shape[1])
    centered = scores - scores.max((1, 2), keepdims=True)
    if not np.isfinite(centered).all() or centered.min() < -500:
        raise ArithmeticError("unsafe attention score range")
    h = np.exp(centered)
    readout = x @ w["V"] @ w["O"] @ w["U"]
    skip = x[-1] @ w["U"]
    z = h[..., None] * (readout[None, ...] + skip[:, None, None, :])
    if not np.isfinite(z).all() or np.abs(z).max() > 1e280:
        raise ArithmeticError("unsafe weighted logit range")
    return np.ascontiguousarray(h), np.ascontiguousarray(z)


def _path(h, z, x):
    idx = (x[:, -1, None], np.arange(4), x)
    def add(a):
        return ((a[:, 0] + a[:, 1]) + a[:, 3]) + a[:, 2]
    return add(z[idx]) / add(h[idx])[:, None]


def path_logits(w, x):
    """FP64 weighted tables and the kernel's summation order, for cross-checks."""
    return _path(*_tables(_checked(w)), np.asarray(x, dtype=np.int64))


def direct_logits(w, x, dtype=np.float64):
    """Ordinary attention forward pass with a per-input softmax and no path tables."""
    E, P, Q, K, V, O, U = (np.asarray(w[k], dtype=dtype) for k in "EPQKVOU")
    t = E[np.asarray(x)] + P
    q = t[:, -1] @ Q
    scores = (q[:, None] * (t @ K)).sum(-1) / dtype(math.sqrt(q.shape[-1]))
    a = np.exp(scores - scores.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    return (t[:, -1] + (a[..., None] * (t @ V)).sum(1) @ O) @ U


def _enumerate(kernel, h, z, q, sample):
    v = len(h)
    margins = np.empty(v**3, dtype=np.float64)
    preds = np.empty(v**3, dtype=np.uint8)
    ties = np.empty_like(preds)
    census = np.zeros((v, 4), dtype=np.int32)
    bad = np.zeros_like(census)
    kernel(v, q, h[q], z[q], margins, preds, ties, census, bad)
    if not np.isfinite(margins).all():
        raise ArithmeticError("non-finite margin")
    for m in range(v):
        for n in range(4):
            size = math.comb(3, n) * m**n if q <= m and (n < 3 or q == m) else 0
            if census[m, n] != size:
                raise ArithmeticError(f"incorrect census at {q},{m},{n}")
    failed = np.flatnonzero(margins <= 0)
    tied = np.flatnonzero(margins == 0)
    wrong = np.count_nonzero(margins < 0) + np.count_nonzero(preds[tied] != np.maximum(
        q, np.maximum(tied // v**2, np.maximum(tied // v % v, tied % v))))
    near = np.flatnonzero(np.abs(margins) <= 1e-9)
    # Each query contributes boundary cases as well as the uniform sample.
    indices = np.unique(np.concatenate((sample, failed[:1], tied[:1], near[:64],
        [0, v**3 - 1, q*(v*v+v+1), margins.argmin(), margins.argmax(), np.abs(margins).argmin()])))
    return dict(
        bad=bad, failed=failed*v + q, ties=int(ties.sum()), target_ties=len(tied),
        incorrect=int(wrong), near=len(near), margin_sum=float(margins.sum()),
        min=float(margins.min()), max=float(margins.max()),
        ids=indices*v + q, margins=margins[indices], preds=preds[indices],
        digest=hashlib.sha256(preds).digest(),
    )


def _audit(w, h, z, rows):
    v = len(h)
    def gather(k):
        return np.concatenate([row[k] for row in rows])
    ids, margins, preds = map(gather, ("ids", "margins", "preds"))
    x = ids[:, None] // (v ** np.arange(3, -1, -1)) % v
    path, direct = _path(h, z, x), direct_logits(w, x)
    approx = direct_logits(w, x, np.float32)
    idx, m = np.arange(len(ids)), x.max(-1)
    competitors = direct.copy()
    competitors[idx, m] = -np.inf
    expected = direct[idx, m] - competitors.max(-1)
    logit_error = float(np.abs(path - direct).max())
    margin_error = float(np.abs(margins - expected).max())
    pred_loss = direct.max(-1) - direct[idx, preds]
    if not (logit_error <= 1e-9 and margin_error <= 2e-9 and pred_loss.max() <= 2e-9):
        raise ArithmeticError(f"direct check failed: {logit_error}, {margin_error}, {pred_loss.max()}")
    def example(i):
        return dict(tokens=x[i].tolist(), target=int(m[i]), pred=int(preds[i]),
                    margin=float(margins[i]), direct_margin=float(expected[i]),
                    direct_pred=int(direct[i].argmax()), fp32_pred=int(approx[i].argmax()))
    errors = np.flatnonzero(preds != m)
    return dict(
        count=len(ids), seed=123, id_sha256=hashlib.sha256(ids.astype("<i8")).hexdigest(),
        max_logit_error=logit_error, max_margin_error=margin_error,
        fp64_disagreements=int(np.count_nonzero(direct.argmax(-1) != preds)),
        fp32_disagreements=int(np.count_nonzero(approx.argmax(-1) != preds)),
        closest=example(np.abs(margins).argmin()), worst=example(margins.argmin()),
        counterexamples=[example(i) for i in errors[:4]],
    )


def _peak():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def run(w, workers=12):
    """Return (stats, bad[q,m,n]). bad_ids in stats lists all non-strict outcomes."""
    w = _checked(w)
    kernel, build = _kernel()
    v = len(w["E"])
    workers = min(v, workers)
    rng = np.random.default_rng(123)
    samples = [np.arange(v**3) if v <= 8 else rng.integers(v**3, size=16) for _ in range(v)]
    t0, c0 = time.perf_counter(), time.process_time()
    h, z = _tables(w)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda q: _enumerate(kernel, h, z, q, samples[q]), range(v)))
    bad = np.stack([r["bad"] for r in rows])
    bad_ids = np.sort(np.concatenate([r["failed"] for r in rows])).tolist()
    def total(k):
        return sum(r[k] for r in rows)
    count = v**4
    correct = count - total("incorrect")
    stats = dict(
        workers=workers, build=build, total=count, correct=correct, incorrect=count - correct,
        accuracy=correct/count, strict_correct=count - len(bad_ids), bad_ids=bad_ids,
        ties=total("ties"), target_ties=total("target_ties"), abs_margin_le_1e9neg=total("near"),
        margin_min=min(r["min"] for r in rows), margin_max=max(r["max"] for r in rows),
        margin_mean=total("margin_sum")/count,
        prediction_sha256=hashlib.sha256(b"".join(r["digest"] for r in rows)).hexdigest(),
        flops_estimate=v**3*(2*v+2) + count*(v+4) + len(bad_ids)*v,
        peak_bytes=int(_peak()), wall_s=time.perf_counter()-t0, cpu_s=time.process_time()-c0,
    )
    t0, c0 = time.perf_counter(), time.process_time()
    stats["audit"] = _audit(w, h, z, rows)
    stats.update(audit_s=time.perf_counter()-t0, audit_cpu_s=time.process_time()-c0)
    return stats, bad
