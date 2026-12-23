"""Trace the two largest Max-of-4 and the largest Max-of-5 raw-count deviations.

Run python -B -m scripts.deviation in the experiment root. Use --fetch to
obtain only missing, hash-checked public cache blobs. Never unpickle them.
"""
import argparse
import csv
import hashlib
import json
import math
import pickletools
import re
import struct
from pathlib import Path

from scripts.base import digest, load_model
from scripts.fetch import download
from proofs import sub
from verification.reference import literal_functions, quad
from verification.subcheck import exact_group
import numpy as np
import torch


def largest(k, limit):
    """Recover integers only in the two small domains with exact binary fractions."""
    names = json.loads(Path("configs/strategies.json").read_bytes())[2:]
    assert names == sub.names
    with Path(f"data/{k}-64-subcubic.csv").open() as stream:
        table = {(int(float(r["seed"])), r["tricks"]): r for r in csv.DictReader(stream)}
    assert len(table) == 15100
    differences = []
    paths = list(Path("results/strategies").glob(f"{k}-64-*.json"))
    assert len(paths) == 151
    for path in paths:
        record = json.loads(path.read_bytes())
        seed = record["model"]["seed"]
        assert path.stem == f"{k}-64-{seed}"
        for i, count in enumerate(record["raw_count"]):
            r = table.pop((seed, names[i]))
            ref = float(r["accuracy-bound"]) * 64**k
            assert abs(ref-round(ref)) < 1e-6
            if count != round(ref):
                differences.append((abs(count-round(ref)), seed, i, count, round(ref), float(r["err-upper-bound"])))
    assert not table
    return len(differences), sorted(differences, reverse=True)[:limit]


def blob(k, seed, key, fetch):
    stem = f"max_of_{k}.py"
    tree = json.loads(Path(f"upstream/{stem}.json").read_bytes())
    item, = (i for i in tree["tree"] if i["path"].startswith(f"{seed}_")
             and i["path"].endswith("/"+key) and ".db/" not in i["path"])
    target = Path("data", ("" if k == 4 else f"k{k}-") + f"main{seed}-{key}.db")
    if fetch and not target.exists():
        download((stem, item["path"], target.name))
    data = target.read_bytes()
    assert len(data) == item["size"]
    assert hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest() == item["sha"]
    return data, dict(file=target.as_posix(), sha256=digest(target), path=item["path"],
                      commit=tree["sha"], git_blob=item["sha"])


def tensor(storage, dtype, shape):
    marker = b"FloatStorage" if dtype == "<f4" else b"LongStorage"
    assert marker in storage[:240] and b"cpu" in storage[:240]
    cells = math.prod(shape)
    size = cells * np.dtype(dtype).itemsize
    assert struct.unpack_from("<q", storage, -size-8)[0] == cells
    return np.frombuffer(storage[-size:], dtype=dtype).reshape(shape).copy()


def fields(block):
    # Only inspect literal opcode arguments, never load objects or run reducers.
    ops = list(pickletools.genops(block))
    return [r for op, r, _ in ops if op.name in {
        "SHORT_BINUNICODE", "BINBYTES", "SHORT_BINBYTES", "BININT", "BININT1", "BININT2", "BINFLOAT"}]


def gap_table(raw, k, index):
    results = {}
    for hit in re.finditer(rb"gbmi\.exp_max_of_n\.verification", raw):
        start = hit.start() - 13
        r = fields(raw[start:start+190000])
        assert r[2:7:2] == ["EUPU_handling", "attention_handling", "attention_error_handling"]
        # Repeated string literals can be BINGET references to the EU value.
        qk = r[3] if r[7] == "torch._utils" else r[7]
        i = sub.names.index(sub.label(qk, r[3], r[5]))
        assert i not in results
        b, = (j for j, x in enumerate(r) if isinstance(x, bytes))
        assert r[b+1:b+8] == [0, 64, 64, k, 64*k, k, 1]
        results[i] = tensor(r[b], "<i8", (64, 64, k))
    assert len(results) == 100
    return results[index]


def verify_table(raw, k, eu, attn, qk):
    key = (f"LargestWrongLogitQuadraticConfig(EUPU_handling='{eu}', attention_handling='{attn}', "
           f"attention_error_handling='{qk}')").encode()
    assert raw.count(key) == 1
    start = raw.index(b"\x80\x04", raw.index(key)+len(key))
    r = fields(raw[start:start+100000])
    a, b = [i for i, x in enumerate(r) if isinstance(x, bytes)]
    width = 1 if qk == "svd" else 64
    assert r[0] == "err_upper_bound" and r[a+1:a+4] == [0, width, 1]
    assert r[b-1] == "largest_wrong_logit" and r[b+1:b+8] == [0, 64, 64, k, 64*k, k, 1]
    assert r[r.index("total_sequences")+1] == 64**k
    return (tensor(r[a], "<f4", (width,)), tensor(r[b], "<f4", (64, 64, k)),
            r[r.index("correct_count_lower_bound")+1])


def factor_svd(a, b):
    # gbmi/utils/FactoredMatrix.py:176-195
    ua, sa, va = torch.svd(a)
    ub, sb, vb = torch.svd(b)
    um, sm, vm = torch.svd((sa[:, None]*va.T) @ ub * sb[None, :])
    return ua @ um, sm, vb @ vm


def trial(ref, w, gap, eu, attn, qk, dtype):
    """Replay the two relevant FactoredMatrix paths, changing dtype only."""
    torch.set_default_dtype(dtype)
    e, p, q, key, v, o, u = (torch.tensor(w[t], dtype=dtype) for t in "EPQKVOU")
    x, y = e+p[-1], e+p.mean(0)
    a, b = x @ q @ key.T, y.T
    left, _, right = factor_svd(a, b)
    l, r = (vec[:, :1]/vec[:, :1].norm(dim=0, keepdim=True) for vec in (left, right))
    # split_SVD and rank-1 products in verification_tools/decomp.py
    al, br = a.T @ l, b @ r
    scores = (l @ (al.T @ br)) @ r.T
    ar, residual = (a.T - al @ l.T).T, b - br @ r.T
    if qk == "max_diff":
        eps = ar.abs() @ (residual.max(dim=1).values - residual.min(dim=1).values)
    else:
        assert qk == "svd"
        eps = (factor_svd(ar, residual)[1][0]*math.sqrt(2)).reshape(1)
    pos = x @ (q @ (key.T @ (p-p.mean(0)).T))
    cfg = ref.LargestWrongLogitQuadraticConfig(EUPU_handling=eu, attention_handling=attn,
                                               attention_error_handling=qk)
    raw = ref.compute_extreme_right_attention_quadratic(scores, min_gap=gap)
    raw[0] -= eps[:, None, None]
    raw[1] += eps[:, None, None]
    ext = ref.compute_extreme_softmaxed_right_attention_quadratic(
        raw, pos, min_gap=gap, attn_scale=math.sqrt(32))
    d = ref.compute_largest_wrong_logit_quadratic(
        ext, W_EP=x, W_U=u, EVOU=e @ v @ o @ u, PVOU=p @ v @ o @ u, min_gap=gap, tricks=cfg)
    return d.numpy(), ref.count_correct_sequences(d, min_gap=gap), eps.numpy()


def diagnose(k, row, ref, fetch):
    delta, seed, i, local_count, cached_count, csv_err = row
    qk, eu, attn = sub.QK[i//10], sub.EU[(i%10)//2], sub.ATTN[i%2]
    assert sub.label(qk, eu, attn) == sub.names[i]
    info, w, _, _ = load_model(f"{k}-64", seed)
    root = Path(f"results/strategies/{k}-64-{seed}")
    record = json.loads(root.with_suffix(".json").read_bytes())
    assert record["model"] == info and record["cert_sha256"] == digest(root.with_suffix(".npz"))
    with np.load(root.with_suffix(".npz"), allow_pickle=False) as z:
        local_gap, local_mask = z["gaps"][i], z["accepted"][i] > 0
    raw, gap_meta = blob(k, seed, "find_min_gaps", fetch)
    gap = gap_table(raw, k, i)
    raw, proof_meta = blob(k, seed, "subcubic_verify_proof", fetch)
    cache_err, cache_logit, count = verify_table(raw, k, eu, attn, qk)
    assert count == cached_count and abs(csv_err-float(cache_err.max())) < 1e-10
    assert np.array_equal(gap, local_gap)
    torch.set_default_dtype(torch.float64)
    scores, err, _ = sub.decompose(w)[i//10]
    def replay(g, eps):
        d, n = quad(ref, w, torch.tensor(g, dtype=torch.long), eu=eu, attn=attn, scores=scores, err=eps)
        return d.numpy(), n
    old, n_old = replay(gap, err)
    new, n_new = replay(local_gap, err)
    assert n_new == n_old == local_count and np.array_equal(old, new, equal_nan=True)
    assert np.array_equal(new < 0, local_mask)
    assert np.array_equal(np.isnan(cache_logit), np.isnan(new))
    assert ref.count_correct_sequences(torch.tensor(cache_logit), min_gap=torch.tensor(gap)) == count
    key, = np.argwhere((cache_logit < 0) != local_mask)
    key = tuple(int(t) for t in key)
    q, m, c = key
    g = int(gap[key])
    assert q == m and c == k-1 and (m-g)**c == delta
    assert exact_group(w, q, m, c, m-g)
    mixed, n_mixed = replay(gap, cache_err)
    trials = {}
    for dtype in [torch.float32, torch.float64]:
        d, n, eps = trial(ref, w, torch.tensor(gap), eu, attn, qk, dtype)
        trials[str(dtype)] = dict(count=n, wrong_bound=float(d[key]),
                                  sign_changes_vs_cache=int(np.sum((d<0) != (cache_logit<0))),
                                  max_abs_error_bound_difference=float(abs(eps-cache_err).max()))
    return dict(k=k, v=64, seed=seed, strategy_id=i+2, raw_index=i, tricks=sub.names[i],
                model_sha256=info["sha256"], local_npz_sha256=record["cert_sha256"],
                upstream=[gap_meta, proof_meta], different_gap_cells=int(np.sum(gap != local_gap)),
                cells=gap.size, sign_changes=1, changed=dict(q=q, m=m, c=c, gap=g),
                delta_count=local_count-count, delta_pp=100*(local_count-count)/64**k,
                cache=dict(count=count, wrong_bound=float(cache_logit[key]), err_max=csv_err),
                quad_fp64=dict(cached_gap_count=n_old, local_gap_count=n_new,
                               wrong_bound=float(new[key]), err_max=float(err.max())),
                quad_fp64_with_cached_error=dict(count=n_mixed, wrong_bound=float(mixed[key])),
                torch_trials=trials, independent_fp64_check_inclusive=True,
                inclusive_group_size=(m-g+1)**c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ref = literal_functions()
    results = {"torch": str(torch.__version__), "numpy": np.__version__,
               "sources": {p: digest(p) for p in [
                   "scripts/deviation.py", "verification/reference.py", "proofs/sub.py",
                   "verification/subcheck.py", "configs/strategies.json",
                   "data/4-64-subcubic.csv", "data/5-64-subcubic.csv"]},
               "grid_mismatches": {}, "cases": []}
    for k, limit in [(4, 2), (5, 1)]:
        n, rows = largest(k, limit)
        results["grid_mismatches"][str(k)] = n
        for row in rows:
            obj = diagnose(k, row, ref, args.fetch)
            results["cases"].append(obj)
            print(k, obj["seed"], obj["strategy_id"], obj["delta_count"], obj["changed"], flush=True)
    out = Path("results/deviation.json")
    if out.exists():
        assert json.loads(out.read_bytes()) == results
    else:
        with out.open("x", encoding="utf-8") as f:
            json.dump(results, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
