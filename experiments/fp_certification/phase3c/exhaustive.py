"""All 64**4 inputs for a Gross model. The numerical F0 audit uses AVX2 + MPFR.

From the workspace root run
python -B -m experiments.fp_certification.phase3c.exhaustive 123 17194 1951
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import preflight
from . import arithmetic as a
from . import checker

HERE = Path(__file__).resolve().parent
SRC = HERE / "exhaustive.cpp"
OUTPUT = HERE / "results"
FLAGS = ["-std=c++17", "-O3", "-mavx2", "-fno-fast-math", "-ffp-contract=off",
         "-mfpmath=sse", "-shared", "-static"] if os.name == "nt" else [
             "-std=c++17", "-O3", "-mavx2", "-fno-fast-math", "-ffp-contract=off",
             "-mfpmath=sse", "-shared", "-fPIC"]


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(folder):
    require(np.core._multiarray_umath.__cpu_features__.get("AVX2"), "AVX2 unavailable")
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if not cxx:
        raise RuntimeError("g++ with MPFR and GMP is required")
    dll = folder / ("f0.dll" if os.name == "nt" else "f0.so")
    subprocess.run([cxx, *FLAGS, str(SRC), "-o", str(dll), "-lmpfr", "-lgmp"], check=True)
    lib = ct.CDLL(str(dll))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.version.restype = ct.c_char_p
    lib.prepare.argtypes = [ptr]*9
    lib.exponents.argtypes = [ct.c_int, ptr, ptr]
    lib.scan.argtypes = [ct.c_int]*3 + [ptr]*6 + [byte, ptr]
    record = dict(compiler=subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
                  mpfr=lib.version().decode(), flags=FLAGS,
                  source_sha256=digest(SRC), driver_sha256=digest(Path(__file__)))
    return lib, record


def as_f32(ints):
    # Integer grid values are exact binary32 inputs, also exact in binary64.
    return (np.asarray(ints, dtype=np.float64) / float(a.ONE)).astype(np.float32)


def tables(lib, weights):
    w = {key: as_f32(matrix) for key, matrix in weights.items()}
    r = np.empty((64, 32), np.float32)
    s = np.empty((64, 4, 64), np.float32)
    v = np.empty((4, 64, 32), np.float32)
    shifts = np.empty((64, 193, 193), np.float32)
    require(lib.prepare(*(w[k] for k in "EPQKV"), r, s, v, shifts) == 0, "front-end hardware")
    for hardware, integer in zip((r, s, v), a.front(weights), strict=True):
        require(np.array_equal(hardware, as_f32(integer)), "front-end disagreement")
    args, index = np.unique(shifts.ravel(), return_inverse=True)
    exps = np.empty_like(args)
    require(lib.exponents(len(args), args, exps) == 0, "MPFR exponential rounding")
    checks = np.linspace(0, len(args)-2, min(len(args)-1, 512), dtype=int)
    for i in checks:
        h = a.exp_neg(int(float(args[i])*a.ONE))
        require(h == int(float(exps[i])*a.ONE), "MPFR versus independent integer enclosure")
    lut = np.ascontiguousarray(exps[index].reshape(shifts.shape))
    return (r, s, v, lut, w["O"], w["U"]), dict(unique_exp_args=len(args)-1,
                                                  integer_exp_rechecks=len(checks))


def probe(lib, arrays, weights, seed):
    coords = list(product((0, 1), repeat=4))
    cases = json.loads((HERE.parent / "preflight.json").read_text("utf-8"))["reference_probes"]
    coords.extend(tuple(item["tokens"]) for item in cases if item["seed"] == seed)
    coords += [(63, 63, 63, 63), (63, 2, 1, 0), (17, 37, 59, 5)]
    result = []
    for x in coords:
        start = (x[0]*64 + x[1])*64 + x[2]
        out = np.empty(1, np.uint8)
        logits = np.empty(64, np.float32)
        require(lib.scan(x[3], start, 1, *arrays, out, logits) == 0, "probe hardware")
        reference = preflight.forward(weights, x)
        require(a.forward(weights, x) == reference, "integer graph disagreement")
        require(np.array_equal(logits, as_f32(reference)), "hardware logit disagreement")
        peak = max(reference)
        status = int(reference.index(peak) != max(x)) + 2*int(reference.count(peak) > 1)
        require(int(out[0]) == status, "hardware prediction status")
        result.append(dict(x=x, predicted=reference.index(peak), status=status))
    return result


def run(lib, meta, seed, workers):
    tic = time.perf_counter()
    weights = checker.load_official(seed)
    arrays, audit = tables(lib, weights)
    prep = time.perf_counter() - tic
    audit["full_logit_probes"] = probe(lib, arrays, weights, seed)
    status = np.empty((64, 64**3), np.uint8)

    def execute(q, count=64**3):
        code = lib.scan(q, 0, count, *arrays, status[q], np.empty(64, np.float32))
        require(code == 0, f"F0 q={q} signal={code}")

    start = time.perf_counter()
    execute(0, 2**16)
    pilot = time.perf_counter() - start
    prefix = status[0, :2**16].copy()
    print(f"{seed}: 2^16 pilot {pilot:.4f}s, projected serial {pilot*256:.1f}s", flush=True)
    require(pilot * 256 < 180, "pilot exceeds time budget")
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, range(64)))
    elapsed = time.perf_counter() - start
    require(np.array_equal(prefix, status[0, :2**16]), "pilot disagreement")
    counts = np.bincount(status.ravel(), minlength=4)
    require(len(counts) == 4, "malformed prediction status")
    # q is the fast axis in C order. Failures include every top tie.
    failed = np.flatnonzero(status.T).astype("<u4")
    for probe_case in audit["full_logit_probes"]:
        i, j, k, q = probe_case["x"]
        require(int(status[q, (i*64+j)*64+k]) == probe_case["status"], "probe versus exhaustive")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    file = OUTPUT / f"failed-{seed}.npy"
    np.save(file, failed, allow_pickle=False)
    result = dict(seed=seed, graph=checker.GRAPH, model_sha256=digest(checker.OLD/f"models/4-64-{seed}.npz"),
                  build=meta, workers=workers, total=64**4, correct=int(counts[0]+counts[2]),
                  strict_correct=int(counts[0]), top_ties=int(counts[2]+counts[3]),
                  failed_count=len(failed), failure_file=file.name, failure_sha256=digest(file),
                  failure_format="uint32 C-order input IDs, all non-strict outcomes including ties",
                  status_counts=dict(strict=int(counts[0]), wrong_unique=int(counts[1]),
                                     correct_tie=int(counts[2]), wrong_tie=int(counts[3])),
                  audit=audit, preparation_s=prep, pilot_s=pilot, scan_s=elapsed,
                  total_s=time.perf_counter()-tic)
    (OUTPUT / f"exhaustive-{seed}.json").write_text(json.dumps(result, indent=2)+"\n", "utf-8")
    print(seed, result["status_counts"], f"scan={elapsed:.3f}s total={result['total_s']:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        lib, meta = build(Path(directory))
        try:
            for seed in args.seeds:
                run(lib, meta, seed, args.workers)
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


if __name__ == "__main__":
    main()
