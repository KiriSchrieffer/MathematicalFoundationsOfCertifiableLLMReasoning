"""Run a single development model. Raw proposals and verified receipts stay separate."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter, process_time
import psutil

from .checker import load_official, OLD
from .certificate import serialize, read_gzip, verify
from .propose import historical_groups, propose

ROOT = Path(__file__).resolve().parent
SEEDS = (123, 17194, 1951)


def pilot(seed, out):
    out = Path(out)
    rawdir = out / "candidates"
    rawdir.mkdir(exist_ok=True, parents=True)
    artifact = rawdir / f"4-64-{seed}.json.gz"
    receipt = out / f"verified-{seed}.json"
    if receipt.exists() or artifact.exists():
        raise FileExistsError("Choose a new batch directory for an independent run")
    sources = {p: sha256((ROOT / p).read_bytes()).hexdigest()
               for p in ("arithmetic.py", "checker.py", "certificate.py", "propose.py", "pilot.py")}
    source_model = OLD / "models" / f"4-64-{seed}.npz"
    start, cpu = perf_counter(), process_time()
    groups = historical_groups(seed)
    w = load_official(seed)
    rows = propose(w, groups)
    generation = perf_counter()
    data = serialize(w, rows)
    artifact.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
    saved = perf_counter()
    # No inputs derived from the in-memory proposal are passed to the proof path.
    independently_loaded = load_official(seed)
    proof = read_gzip(artifact)
    loaded = perf_counter()
    result = verify(independently_loaded, proof)
    done = perf_counter()
    proposed = {(r[0],r[1],r[2]) for r in rows}
    missing = [[q,m,n] for q,m,n,_ in groups if (q,m,n) not in proposed]
    result.update(seed=seed, candidate_groups=len(groups), not_proposed=missing, sources=sources,
                  npz_sha256=sha256(source_model.read_bytes()).hexdigest(),
                  archived_bytes=artifact.stat().st_size, proof_bytes=len(proof),
                  python=platform.python_version(), platform=platform.platform(),
                  timing_seconds=dict(generate=generation-start, write=saved-generation,
                                      reload=loaded-saved, verify=done-loaded, total=done-start,
                                      cpu=process_time()-cpu),
                  peak_working_set_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None))
    receipt.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    pilot(args.seed, args.out)
