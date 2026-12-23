"""Full-domain margin census for F0. Keep these diagnostics out of proof search.

From the project root run python -B -m experiments.fp_certification.phase3d.margins
or supply --out NEW_DIRECTORY for an independent replay.
"""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from ..phase3c import arithmetic as fp, checker, exhaustive as f0
from ..phase3c.exhaustive import digest, require
from ..phase3c.propose import historical_groups


HERE = Path(__file__).resolve().parent
SRC = HERE / "margins.cpp"
UPPER = ("0", "1e-5", "1e-4", "1e-3", "1e-2", "0.1", "1")
SEEDS = (123, 17194, 1951)


def floor_float64(text):
    """Greatest binary64 not exceeding the exact decimal threshold."""
    exact = Fraction(text)
    value = float(exact)
    if Fraction(value) > exact:
        value = float(np.nextafter(value, -np.inf))
    require(Fraction(value) <= exact < Fraction(float(np.nextafter(value, np.inf))), "threshold")
    return value


def bins_of(margin):
    edges = [floor_float64(x) for x in UPPER]
    return np.searchsorted(edges, margin, side="left").astype(np.uint8)


def outside(seed):
    mask = np.zeros((64, 64, 4, 64), dtype=bool)
    for q, m, n, S in historical_groups(seed):
        mask[q, m, n, S if n else [m]] = True
    # Enumerate C-order IDs by fixing the first token. A low token must be
    # accepted at every occupied slot. When n=0 the mask uses the m sentinel.
    rest = np.indices((64,)*3, dtype=np.uint8).reshape(3, -1)
    b, c, q = rest
    maximum = np.maximum.reduce(rest)
    inside = np.empty((64, 64**3), dtype=bool)
    for a in range(64):
        m = np.maximum(a, maximum)
        n = np.add(a < m, b < m, dtype=np.uint8) + (c < m)
        ok = (n != 0) | mask[q, m, 0, m]
        for token in (a, b, c):
            ok &= (token == m) | mask[q, m, n, token]
        inside[a] = ok
    return ~inside.ravel()


def margin_table(lib, arrays, workers):
    out = np.empty((64, 64**3), dtype=np.float64)

    def scan(q):
        code = lib.margins(q, *arrays, out[q])
        require(code == 0, f"margin scan q={q}, status={code}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(scan, range(64)))
    return np.ascontiguousarray(out.T).ravel()


def run(lib, seed, workers, meta, output):
    dest = output / f"margins-{seed}.json"
    table = dest.with_suffix(".npz")
    if dest.exists() or table.exists():
        raise FileExistsError(f"Choose a new output directory for {seed}")
    old = f0.OUTPUT / f"exhaustive-{seed}.json"
    record = json.loads(old.read_text("utf-8"))
    require(meta["f0_source_sha256"] == record["build"]["source_sha256"], "F0 source")
    require(meta["f0_driver_sha256"] == record["build"]["driver_sha256"], "F0 driver")
    w = checker.load_official(seed)
    require(record["model_sha256"] == digest(checker.OLD / f"models/4-64-{seed}.npz"), "model")
    arrays, audit = f0.tables(lib, w)
    margins = margin_table(lib, arrays, workers)
    require(margins.size == 64**4 and np.isfinite(margins).all(), "invalid F0 margins")
    categories = bins_of(margins)
    ext = outside(seed)
    fail = f0.OUTPUT / f"failed-{seed}.npy"
    require(digest(fail) == record["failure_sha256"], "failure digest")
    require(np.array_equal(np.flatnonzero(categories == 0), np.load(fail, allow_pickle=False)),
            "nonpositive margins disagree with F0")
    verified = json.loads((f0.OUTPUT/f"verified-{seed}.json").read_text("utf8"))
    require(int((~ext).sum()) == verified["certified"], "Cubic coverage mismatch")
    require(not np.any((~ext) & (categories == 0)), "nonpositive certified margin")
    checks = {}

    def verify(identifier):
        if identifier in checks:
            return identifier
        x = list(map(int, np.unravel_index(identifier, (64,)*4)))
        target = max(x)
        logits = fp.forward(w, x)
        rival = max((j for j in range(64) if j != target), key=logits.__getitem__)
        gap = Fraction(logits[target]-logits[rival], fp.ONE)
        require(gap == Fraction(float(margins[identifier])), f"integer gap disagrees at {x}")
        require(sum(gap > Fraction(t) for t in UPPER) == categories[identifier], "bin disagreement")
        checks[identifier] = dict(x=x, target=target, rival=rival, exact=str(gap),
                                  decimal=float(gap), bin=int(categories[identifier]),
                                  outside=bool(ext[identifier]))
        return identifier

    def summary(choose):
        idx = np.flatnonzero(choose)
        b = categories[idx]
        counts = np.bincount(b, minlength=8)
        samples = [verify(int(idx[np.argmax(b == j)])) if counts[j] else None for j in range(8)]
        values = margins[idx]
        indices = {}
        for sign, keep in (("positive", values > 0), ("negative", values < 0)):
            sel = np.flatnonzero(keep)
            if len(sel):
                indices["min_"+sign] = verify(int(idx[sel[np.argmin(values[sel])]]))
                indices["max_"+sign] = verify(int(idx[sel[np.argmax(values[sel])]]))
        return dict(total=len(idx), counts=counts.tolist(), example_ids=samples, **indices)

    for index in np.flatnonzero(np.abs(margins) <= floor_float64("1e-5")):
        verify(int(index))
    inside_stats = summary(~ext)
    outside_stats = summary(ext)
    ids = np.flatnonzero(ext).astype("<u4")
    bins = categories[ids]
    np.savez_compressed(table, ids=ids, bins=bins)
    result = dict(seed=seed, graph=record["graph"], model_sha256=record["model_sha256"],
                  failure_sha256=record["failure_sha256"], failure_ids_match=True,
                  cub_mask_sha256=digest(checker.OLD / f"results/base/4-64-{seed}.npz"),
                  total=len(categories), workers=workers, build=meta, f0_checks=audit,
                  margin="binary32 target minus greatest rival, binary64 FastTwoSum residual checked zero",
                  id_format="C-order 64^4; uint32 ids and uint8 bins for outside only",
                  upper_inclusive=[*UPPER, "+infinity"], bins_sha256=digest(table),
                  inside=inside_stats, outside=outside_stats, integer_checks=checks,
                  integer_replayed_abs_le_1e5neg=int((np.abs(margins) <= floor_float64("1e-5")).sum()))
    with dest.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{seed} inside {inside_stats['counts']} outside {outside_stats['counts']} integer checks {len(checks)}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    require(1 <= args.workers <= 16, "worker count")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        with patch.object(f0, "SRC", SRC):
            lib, meta = f0.build(Path(folder))
        try:
            meta.update(driver_sha256=digest(Path(__file__)), f0_source_sha256=digest(f0.SRC),
                        f0_driver_sha256=digest(Path(f0.__file__)))
            f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
            f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            lib.margins.argtypes = [ct.c_int]+[f32]*6+[f64]
            lib.margins.restype = ct.c_int
            for seed in args.seeds:
                run(lib, seed, args.workers, meta, args.out)
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


if __name__ == "__main__":
    main()
