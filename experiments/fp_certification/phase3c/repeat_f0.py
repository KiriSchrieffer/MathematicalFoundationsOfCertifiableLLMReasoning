"""Repeat MPFR+AVX2 validation into a new folder without altering earlier results."""
import argparse
import json
from pathlib import Path
import tempfile
import os

from . import exhaustive
from .audit import SEEDS, read
from .checker import require


def repeat(output, workers):
    require(1 <= workers <= 16, "worker count")
    output.mkdir(exist_ok=False, parents=True)
    archive = exhaustive.HERE/"results"
    old = exhaustive.OUTPUT
    exhaustive.OUTPUT = output
    results = []
    try:
        with tempfile.TemporaryDirectory() as build_dir:
            lib, meta = exhaustive.build(Path(build_dir))
            try:
                for seed in SEEDS:
                    exhaustive.run(lib, meta, seed, workers)
                    name = f"exhaustive-{seed}.json"
                    first, second = read(archive/name), read(output/name)
                    for field in ("seed", "graph", "model_sha256", "status_counts", "audit",
                                  "total", "strict_correct", "failure_sha256"):
                        require(first[field] == second[field], f"F0 repeat differs: {seed}, {field}")
                    results.append(second)
            finally:
                if os.name == "nt":
                    import _ctypes
                    _ctypes.FreeLibrary(lib._handle)
    finally:
        exhaustive.OUTPUT = old
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = repeat(args.out, args.workers)
    summary = [dict(seed=r["seed"], workers=r["workers"], scan_s=r["scan_s"], total_s=r["total_s"],
                    failure_sha256=r["failure_sha256"]) for r in results]
    (args.out/"comparison.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("All non-strict ID sets, probes and predictions by status match the archive.")
