"""Rebuild aggregate evidence. --replay rechecks every raw claim without the producer."""
import argparse
from base64 import b64decode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np

from .certificate import read_gzip, verify, parse, header
from .checker import load_official, OLD, require

HERE = Path(__file__).resolve().parent
SEEDS = (123, 17194, 1951)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def check_sources(known):
    for name, signature in known.items():
        require(digest(HERE / name) == signature, f"source mismatch: {name}")


def check_small(root):
    small = read(root / "small.json")
    check_sources(small["code_sha256"])
    grid = set(product((3, 5, 8), (2, 3, 4, 5), (1, 4), range(10)))
    require(small["suite"] == "full" and small["passed"] and small["models"] == 240, "small audit missing")
    counts = Counter()
    for model in small["records"]:
        key = tuple(model["config"])
        require(key in grid and model["passed"], "duplicate or failed synthetic model")
        grid.remove(key)
        v, k, d, _ = key
        raw = b64decode(model["f32le"], validate=True)
        require(sha256(raw).hexdigest() == model["sha256"] and len(raw) == 4*d*(2*v+k+4*d),
                "small model payload")
        values = model["stats"]
        require(values["inputs"] == v**k and values["logits_compared"] == v**(k+1)
                and values["pointwise_bounds"] == v**k*(v-1), "incomplete small audit")
        require(all(values[x] == 0 for x in ("false_acceptances", "forward_disagreements", "dp_disagreements")),
                "small model violation")
        counts.update(values)
    require(not grid and dict(counts) == small["totals"], "small totals")
    return dict(counts)


def census(groups, failures):
    """Separate vectorized membership census on the entire 64^4 domain, no DP."""
    mask = np.zeros((64, 64, 4, 64), dtype=bool)
    for q, m, n, S, _ in groups:
        mask[q, m, n, S if n else [m]] = True
    cover = np.empty((64, 64**3), dtype=bool)
    a, b, c = np.indices((64,)*3, dtype=np.uint8).reshape((3, -1))
    peak = np.maximum(np.maximum(a, b), c)
    for q in range(64):
        m = np.maximum(peak, q)
        n = (a < m).astype(np.uint8) + (b < m) + (c < m)
        good = (n != 0) | mask[q, m, 0, m]
        for x in (a, b, c):
            good &= (x == m) | mask[q, m, n, x]
        cover[q] = good
    # Failure IDs are in C order, last token q varying fastest.
    bad = failures[cover[failures % 64, failures // 64]]
    require(not len(bad), f"false acceptance, first IDs: {bad[:8]}")
    return int(cover.sum()), mask


def one_model(job):
    root, seed, replay = job
    w = load_official(seed)
    certfile = root / "candidates" / f"4-64-{seed}.json.gz"
    raw = read_gzip(certfile)
    receipt = read(root / f"verified-{seed}.json")
    f0 = read(root / f"exhaustive-{seed}.json")
    require(receipt["status"] == "verified" and receipt["seed"] == seed == f0["seed"], "wrong model")
    require(receipt["proof_sha256"] == sha256(raw).hexdigest(), "wrong certificate")
    check_sources(receipt["sources"])
    check_sources({"exhaustive.cpp": f0["build"]["source_sha256"], "exhaustive.py": f0["build"]["driver_sha256"]})
    require(receipt["npz_sha256"] == f0["model_sha256"] == digest(OLD/"models"/f"4-64-{seed}.npz"),
            "model not bound")
    require(receipt["graph"] == f0["graph"] and all(receipt[k] == v for k, v in header(w).items()),
            "execution mismatch")
    if replay:
        proof = verify(w, raw)
        require(all(receipt[k] == v for k, v in proof.items()), "verification replay changed")
    groups = parse(w, raw)
    file = root / f"failed-{seed}.npy"
    require(digest(file) == f0["failure_sha256"], "F0 failure digest mismatch")
    failed = np.load(file, allow_pickle=False)
    require(failed.dtype == np.dtype("<u4") and failed.ndim == 1 and np.all(failed < 64**4)
            and np.all(failed[1:] > failed[:-1]), "F0 failure IDs invalid")
    require(f0["total"] == receipt["domain"] == 64**4 and
            len(failed) == f0["failed_count"] == f0["total"]-f0["strict_correct"], "F0 count")
    certified, mask = census(groups, failed)
    require(receipt["certified"] == certified, "independent domain census failed")
    require(receipt["groups"] == len(groups) and receipt["branches"] == sum(len(g[-1]) for g in groups)
            and receipt["rival_checks"] == 63*receipt["branches"], "receipt count mismatch")
    # This retention refers only to the legacy candidate mask, not the real-arithmetic baseline.
    oldpath = OLD / "results" / "base" / f"4-64-{seed}.npz"
    require(digest(oldpath) == read(oldpath.with_suffix(".json"))["cert_sha256"], "legacy archive changed")
    with np.load(oldpath, allow_pickle=False) as old:
        old_ids = np.ravel_multi_index(old["failed"].T, (64,)*4)
        require(np.array_equal(mask, np.unpackbits(old["mask"], axis=-1)), "unverified legacy groups")
    require(receipt["not_proposed"] == [] and receipt["candidate_groups"] == len(groups), "omitted groups")
    return dict(seed=seed, domain=64**4, certified=certified, groups=len(groups), branches=receipt["branches"],
                rival_checks=receipt["rival_checks"], strict=f0["strict_correct"], top_ties=f0["top_ties"],
                failed=len(failed), false_accepted=0, correct_uncovered=f0["strict_correct"]-certified,
                legacy_set_identical=True, new_failure_ids=np.setdiff1d(failed, old_ids).tolist(),
                removed_failure_ids=np.setdiff1d(old_ids, failed).tolist(),
                archive_sha256=digest(certfile), proof_sha256=receipt["proof_sha256"],
                verify_s=receipt["timing_seconds"]["verify"], total_s=receipt["timing_seconds"]["total"],
                f0_total_s=f0["total_s"], bytes_gzip=receipt["archived_bytes"])


def run(root, replay):
    stats = check_small(root)
    mutations = read(root / "mutations.json")
    check_sources(mutations["source_sha256"])
    require(mutations["status"] == "passed" and mutations["invalid_rejected"] == len(mutations["rejected"]) == 27,
            "mutation audit incomplete")
    jobs = [(root, seed, replay) for seed in SEEDS]
    if replay:
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(one_model, jobs))
    else:
        rows = list(map(one_model, jobs))
    keys = ("domain", "certified", "groups", "branches", "rival_checks", "strict", "failed", "top_ties",
            "false_accepted", "correct_uncovered")
    return dict(verified_by_fresh_replay=replay, audit_sha256=digest(Path(__file__)),
                small_totals=stats, invalid_rejected=mutations["invalid_rejected"],
                pilots=rows, totals={key:sum(row[key] for row in rows) for key in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    data = json.dumps(run(options.root, options.replay), indent=2) + "\n"
    if options.output:
        with options.output.open("x", encoding="utf8", newline="\n") as file:
            file.write(data)
    print(data, end="")
