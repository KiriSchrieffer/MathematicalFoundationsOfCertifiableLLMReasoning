"""Run the frozen Phase 2 protocol and preserve its independently checkable artifacts."""
import argparse
import csv
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc


# Set thread controls before NumPy and Torch load their numeric runtimes.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch

from formal_checker import check
from run import (BATCH, RANK, SCALE, SEEDS, STEPS, VOCAB, WIDTH, all_tokens, bounds_for_first,
                 certificate_partition, count_partition, encode_json, expand_ranges, proxy_rank, train)


HERE = Path(__file__).resolve().parent
METHODS = ("A", "B", "C")
SAFE = (1 << 63) - 1


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    incoming = path.with_suffix(path.suffix + ".tmp")
    incoming.write_bytes(encode_json(value))
    incoming.replace(path)


def host_info():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (field, ctypes.c_ulonglong) for field in
            ("total_phys", "avail_phys", "total_page", "avail_page", "total_v", "avail_v", "ext_avail_v")
        ]

    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    return {"cpu_model": cpu, "physical_memory_bytes": memory.total_phys,
            "available_memory_at_start_bytes": memory.avail_phys, "logical_processors": os.cpu_count(),
            "windows": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": "CPU", "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "numeric_thread_environment": {k: os.environ[k] for k in
                                           ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}}


def working_set():
    class ProcessMemory(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (k, ctypes.c_size_t) for k in ("peak_working", "working", "quota_peak_paged", "quota_paged",
                                          "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pid_handle = kernel.GetCurrentProcess
    pid_handle.restype = wintypes.HANDLE
    measure = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    measure.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    measure.restype = wintypes.BOOL
    counters = ProcessMemory()
    counters.size = ctypes.sizeof(counters)
    if not measure(pid_handle(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters


def weights_for(model):
    return [[1 << (t - min(row)) for t in row] for row in model["score_ticks"]]


def exact_table(model, length):
    """Exact precomputed numerators, with an overflow check for every query/class."""
    weights = weights_for(model)
    table = [
        [[w * (model["skip"][q][c] + val) for c, val in enumerate(row)]
         for w, row in zip(weights[q], model["value"])]
        for q in range(VOCAB)
    ]
    # The final token equals q. This also bounds every partial sum in any reduction order.
    safe_bound = max(
        (length - 1) * max(abs(row[c]) for row in tokens) + abs(tokens[q][c])
        for q, tokens in enumerate(table) for c in range(VOCAB)
    )
    use_int64 = safe_bound <= SAFE
    return np.array(table, dtype=np.int64 if use_int64 else object), safe_bound


def exact_predictions(tokens, table):
    labels = []
    if table.dtype == object:
        for start in range(0, len(tokens), BATCH):
            batch = tokens[start:start + BATCH]
            labels.append(table[batch[:, -1, None], batch].sum(axis=1).argmax(axis=1))
    else:
        tensor = torch.from_numpy(table)
        for start in range(0, len(tokens), BATCH):
            batch = torch.from_numpy(tokens[start:start + BATCH])
            labels.append(tensor[batch[:, -1, None], batch].sum(dim=1).argmax(dim=1).numpy())
    return np.concatenate(labels) if labels else np.empty(0, dtype=np.int64)


def class_list(m):
    return [c for c in range(VOCAB) if c != m]


def count_ranges(m, q, count, length):
    for small in itertools.combinations(range(length - 1), count):
        yield [range(m) if i in small else range(m, m + 1) for i in range(length - 1)] + [range(q, q + 1)]


def prove_B(model, length, proof):
    weights = weights_for(model)
    extrema = {}
    for m, q, count in count_partition(length):
        if (m, q) not in extrema:
            pieces = []
            for c in class_list(m):
                offset = model["skip"][q][m] - model["skip"][q][c]
                values = [w * (row[m] - row[c] + offset)
                          for w, row in zip(weights[q], model["value"][:m + 1])]
                pieces.append((min(values[:m], default=0), values[m], values[q]))
            extrema[m, q] = pieces
        if all(count * lo + (length - 1 - count) * hi + tail > 0
               for lo, hi, tail in extrema[m, q]):
            proof["groups"].append({"key": [m, q, count], "competitors": class_list(m)})
    return proof


def prove_C(model, length, proof):
    weights = weights_for(model)
    original = np.array(model["value"], dtype=np.int64)
    left, right = proxy_rank(original)
    proxy = (left @ right).tolist()
    residuals = np.abs(original - np.array(proxy, dtype=np.int64)).max(axis=1).tolist()
    proof.update(left=left.tolist(), right=right.tolist())
    for (m, q, first), ranges in certificate_partition(length):
        eps = max(residuals[max_token] for r in set(ranges) for max_token in r)
        margin = 2 * eps + 1
        cands = class_list(m)
        for c in cands:
            offset = model["skip"][q][m] - model["skip"][q][c] - margin
            weighted = [w * (row[m] - row[c] + offset) for w, row in zip(weights[q], proxy[:m + 1])]
            if sum(min(weighted[t] for t in r) for r in ranges) < 0:
                break
        else:
            proof["groups"].append({"key": [m, q, first], "competitors": cands,
                                    "eps_units": eps, "margin_units": margin})
    return proof


def proof_ranges(method, key, length):
    return count_ranges(*key, length) if method == "B" else (bounds_for_first(*key, length),)


def complement(method, proof, model, length):
    accepted = {tuple(group["key"]) for group in proof["groups"]}
    keys = count_partition(length) if method == "B" else (key for key, _ in certificate_partition(length))
    blocks = [expand_ranges(rr) for key in keys if key not in accepted
              for rr in proof_ranges(method, key, length)]
    if not blocks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None, None
    tokens = np.concatenate(blocks)
    table, bound = exact_table(model, length)
    ids = np.ravel_multi_index(tokens.T, (VOCAB,) * length)
    return ids, exact_predictions(tokens, table), str(table.dtype), bound


@dataclass
class Outcome:
    proof_bytes: bytes
    proof: dict
    certified: int
    indices: np.ndarray
    predictions: np.ndarray
    dtype: str | None
    bound_units: int | None
    stages_ms: dict


def execute(method, model_bytes, length):
    start = time.perf_counter_ns()
    model = json.loads(model_bytes)
    if method == "A":
        table, bound = exact_table(model, length)
        prepared = time.perf_counter_ns()
        labels = exact_predictions(all_tokens(length), table)
        return Outcome(b"", {"groups": []}, 0, np.arange(len(labels)), labels, str(table.dtype), bound,
                       {"prepare": (prepared - start) / 1e6,
                        "exhaustive": (time.perf_counter_ns() - prepared) / 1e6})
    proof = {"format": "max-of-k-v2", "method": method, "model_sha256": digest(model_bytes),
             "length": length, "groups": []}
    proof = (prove_B if method == "B" else prove_C)(model, length, proof)
    raw = encode_json(proof)
    generated = time.perf_counter_ns()
    verified = check(model_bytes, raw)
    checked = time.perf_counter_ns()
    ids, labels, dtype, bound = complement(method, proof, model, length)
    if verified + len(ids) != VOCAB**length:
        raise AssertionError("certificate count and exact complement do not exhaust the domain")
    return Outcome(raw, proof, verified, ids, labels, dtype, bound,
                   {"generate": (generated - start) / 1e6, "check": (checked - generated) / 1e6,
                    "fallback": (time.perf_counter_ns() - checked) / 1e6})


def expand(method, outcome, length):
    predictions = np.full(VOCAB**length, -1, dtype=np.int64)
    accepted = np.zeros(len(predictions), dtype=bool)
    for group in outcome.proof["groups"]:
        key = group["key"]
        for rr in proof_ranges(method, key, length):
            ids = np.ravel_multi_index(expand_ranges(rr).T, (VOCAB,) * length)
            if accepted[ids].any():
                raise AssertionError("assembled proof groups overlap")
            accepted[ids] = True
            predictions[ids] = key[0]
    if int(accepted.sum()) != outcome.certified:
        raise AssertionError("expanded mask and independent checker disagree")
    if accepted[outcome.indices].any() or len(np.unique(outcome.indices)) != len(outcome.indices):
        raise AssertionError("assembled fallback overlaps proof or itself")
    predictions[outcome.indices] = outcome.predictions
    return predictions, accepted


def scalar_oracle(model_bytes, a_prediction, audit_path):
    model = json.loads(model_bytes)
    weights = weights_for(model)
    cols = ("x0", "x1", "x2", "spec_answer", "exact_prediction", "target_gap_numerator",
            "target_gap_denominator", "prediction_error", "top_tie", "target_tie", "low_positive_gap")
    counts = {k: 0 for k in cols[-4:]}
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for idx, x in enumerate(itertools.product(range(VOCAB), repeat=3)):
            q, m = x[-1], max(x)
            depth = sum(weights[q][t] for t in x)
            z = [depth * model["skip"][q][c]
                 + sum(weights[q][t] * model["value"][t][c] for t in x) for c in range(VOCAB)]
            y = z.index(max(z))
            numerator, denominator = z[m] - max(z[c] for c in class_list(m)), depth * SCALE
            flags = (y != m, z.count(z[y]) > 1, numerator == 0, 0 < numerator <= denominator)
            for name, flag in zip(cols[-4:], flags):
                counts[name] += int(flag)
            writer.writerow((*x, m, y, numerator, denominator, *map(int, flags)))
            if y != int(a_prediction[idx]):
                write_json(audit_path.with_name("failure-scalar.json"), {"tokens": x, "scalar": y,
                                                                        "batch": int(a_prediction[idx])})
                raise AssertionError("batched exact and independent scalar oracle disagree")
    return counts


def adversarial(out, seed, method, raw, outcome):
    proof = json.loads(outcome.proof_bytes)
    mutants = [("wrong_model_bytes", raw + b" ", proof)]
    if proof["groups"]:
        group = proof["groups"][0]
        mutants += [
            ("missing_competitor", raw, {**proof, "groups": [{**group, "competitors": group["competitors"][:-1]}]}),
            ("duplicate_group", raw, {**proof, "groups": [group, group]}),
        ]
    if method == "C":
        eligible = next((g for g in proof["groups"] if g["eps_units"] > 0), None)
        if eligible is not None:
            mutants.append(("understated_residual", raw, {**proof, "groups": [
                {**eligible, "eps_units": eligible["eps_units"] - 1}]}))
        if proof["groups"]:
            mutants.append(("overstated_margin", raw, {**proof, "groups": [
                {**proof["groups"][0], "margin_units": 10**30}]}))
    rejections = {}
    for name, model, fake in mutants:
        try:
            check(model, encode_json(fake))
        except ValueError as error:
            rejections[name] = str(error)
        else:
            write_json(out / f"failure-attack-{seed}-{method}.json", {"test": name, "proof": fake})
            raise AssertionError(f"independent checker accepted {name}")
    return rejections


def save_negative_witness(output):
    from test_formal_checker import certificate, encoded, group, logits, toy_model

    model = toy_model()
    model["skip"][0] = [0, -10, 1]
    raw = encoded(model)
    write_dir = output / "negative-witness"
    write_dir.mkdir(exist_ok=True)
    (write_dir / "model.json").write_bytes(raw)
    x = (0, 0, 0)
    z = logits(model, x)
    cases = {}
    for method in ("B", "C"):
        claim = group(method, (0, 0, 0), eps=0, margin=1)
        claim["competitors"] = [1]
        proof = encoded(certificate(raw, method, 3, [claim]))
        (write_dir / f"omitted-{method}.json").write_bytes(proof)
        try:
            check(raw, proof)
        except ValueError as error:
            cases[method] = str(error)
        else:
            raise AssertionError(f"{method} accepted omission on the saved negative witness")
    write_json(write_dir / "witness.json", {"input": x, "target": max(x), "winner": z.index(max(z)),
                                            "exact_logits": list(map(str, z)), "rejected": cases})


def memory_worker(method, raw, length):
    prior = working_set()
    tracemalloc.start()
    result = execute(method, raw, length)
    tracked_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    later = working_set()
    return {"windows_peak_working_set_bytes": later.peak_working, "working_set_before_bytes": prior.working,
            "lifetime_peak_before_bytes": prior.peak_working, "peak_traced_allocated_bytes": tracked_peak,
            "validated_inputs": result.certified + len(result.indices)}


def child_memory(model_path, length, method):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--memory-worker", method,
           "--model", str(model_path), "--length", str(length)]
    output = subprocess.check_output(cmd, text=True, encoding="utf-8")
    return json.loads(output)


def benchmark(raw, length, repetitions, warmups, out, seed):
    for _ in range(warmups):
        for method in METHODS:
            execute(method, raw, length)
    sample = {m: [] for m in METHODS}
    last = {}
    for i in range(repetitions):
        offset = i % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = time.perf_counter_ns()
            result = execute(method, raw, length)
            sample[method].append({"total_ms": (time.perf_counter_ns() - start) / 1e6, **result.stages_ms})
            last[method] = result

    reference = last["A"].predictions
    truth = all_tokens(length).max(axis=1)
    case = {"seed": seed, "length": length, "input_count": len(reference), "methods": {}}
    if length == 3:
        case["scalar_audit"] = scalar_oracle(raw, reference, out / f"audit-{seed}-k3.csv")
    for method, outcome in last.items():
        predictions, accepted = expand(method, outcome, length)
        against = (predictions != reference) & (predictions >= 0)
        false_accept = accepted & ((predictions != truth) | (predictions != reference))
        unknown = int((predictions < 0).sum())
        if false_accept.any() or against.any() or unknown:
            exceptional = false_accept | against | (predictions < 0)
            i = int(np.flatnonzero(exceptional)[0])
            witness = np.unravel_index(i, (VOCAB,) * length)
            write_json(out / f"failure-{seed}-{method}-k{length}.json",
                       {"tokens": tuple(map(int, witness)), "expected": int(truth[i]),
                        "reference": int(reference[i]), "observed": int(predictions[i]),
                        "claimed_group": bool(accepted[i]), "proof": outcome.proof})
            raise AssertionError(f"{method} failed exact comparison, witness saved")
        method_result = {
            "correct": int((predictions == truth).sum()), "accuracy": float(np.mean(predictions == truth)),
            "certificate_inputs": outcome.certified, "certificate_fraction": outcome.certified / len(reference),
            "batches_with_more_than_one_input": sum(
                sum(math.prod(len(r) for r in ranges) for ranges in proof_ranges(method, g["key"], length)) > 1
                for g in outcome.proof["groups"]),
            "fallback_inputs": len(outcome.indices) if method != "A" else 0,
            "direct_inputs": len(outcome.indices),
            "false_accepts": int(false_accept.sum()), "unknown_inputs": unknown,
            "prediction_disagreements": int(against.sum()),
            "integer_dtype": outcome.dtype, "exact_bound_units": outcome.bound_units,
            "proof_bytes": len(outcome.proof_bytes), "timings": sample[method],
            "medians_ms": {k: statistics.median(r[k] for r in sample[method]) for k in sample[method][0]},
            "prediction_sha256": digest(predictions.astype("<i8", copy=False).tobytes()),
        }
        if method != "A":
            proof_file = out / f"proof-{method}-{seed}-k{length}.json"
            proof_file.write_bytes(outcome.proof_bytes)
            method_result["proof_sha256"] = digest(outcome.proof_bytes)
            if length == 3:
                method_result["rejected_mutations"] = adversarial(out, seed, method, raw, outcome)
        case["methods"][method] = method_result
    return case


def append_progress(path, message):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")
    print(message, flush=True)


def protocol_lock():
    names = ("protocol.json", "PROTOCOL.md", "run.py", "formal_run.py", "formal_checker.py",
             "test_formal_checker.py", "diagnose.py")
    sources = {name: digest((HERE / name).read_bytes()) for name in names}
    return {"protocol_sha256": sources["protocol.json"], "files_sha256": sources}


def run_protocol(output, resume):
    source = (HERE / "protocol.json").read_bytes()
    config = json.loads(source)
    assert config["architecture"]["vocab"] == VOCAB and config["architecture"]["embedding_width"] == WIDTH
    assert SEEDS == tuple(config["training"]["model_seeds"]) and STEPS == config["training"]["steps"]
    assert config["model_semantics"]["gate_rank"] == RANK and config["model_semantics"]["scale"] == SCALE
    assert config["benchmark"]["enumeration_batch"] == BATCH and config["benchmark"]["threads"] == 1
    lock = protocol_lock()
    if resume:
        original = json.loads((output / "protocol-lock.json").read_bytes())
        if {key: original[key] for key in lock} != lock:
            raise ValueError("resume requires the exact locked protocol and source files")
        lock = original
        # Repeat timings in a fresh directory if any stable execution runtime changed.
        now = host_info()
        if any(now[k] != v for k, v in lock["environment"].items() if k != "available_memory_at_start_bytes"):
            raise ValueError("resume requires the original host and runtime")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "protocol.json").write_bytes(source)
        lock["environment"] = host_info()
        write_json(output / "protocol-lock.json", lock)
    progress = output / "progress.log"
    append_progress(progress, f"protocol-lock {lock['protocol_sha256']}")
    save_negative_witness(output)
    models = {}
    for seed in SEEDS:
        model_path = output / f"model-{seed}.json"
        weight_path = output / f"training-weights-{seed}.npz"
        meta = output / f"checkpoint-{seed}.json"
        if meta.is_file():
            obs = json.loads(meta.read_bytes())
            assert digest(model_path.read_bytes()) == obs["model_sha256"]
            assert digest(weight_path.read_bytes()) == obs["weights_sha256"]
        else:
            start = time.perf_counter_ns()
            trained, model, obs = train(seed)
            obs["train_seconds"] = (time.perf_counter_ns() - start) / 1e9
            model_path.write_bytes(encode_json(model))
            np.savez(weight_path, **{k: a.numpy() for k, a in trained.state_dict().items()})
            obs.update(model_sha256=digest(model_path.read_bytes()), weights_sha256=digest(weight_path.read_bytes()))
            write_json(meta, obs)
        models[str(seed)] = obs
        append_progress(progress, f"checkpoint-ready seed={seed} model={obs['model_sha256']}")
    cases = []
    for length in config["domain"]["lengths"]:
        for seed in SEEDS:
            file = output / f"case-{seed}-k{length}.json"
            model_path = output / f"model-{seed}.json"
            if file.is_file():
                case = json.loads(file.read_bytes())
                for method in ("B", "C"):
                    proof = (output / f"proof-{method}-{seed}-k{length}.json").read_bytes()
                    assert digest(proof) == case["methods"][method]["proof_sha256"]
                    assert check(model_path.read_bytes(), proof) == case["methods"][method]["certificate_inputs"]
            else:
                append_progress(progress, f"benchmark-start seed={seed} length={length}")
                case = benchmark(model_path.read_bytes(), length, config["benchmark"]["repetitions"],
                                 config["benchmark"]["warmups"], output, seed)
                for method in METHODS:
                    case["methods"][method]["memory"] = child_memory(model_path, length, method)
                write_json(file, case)
            cases.append(case)
            append_progress(progress, f"case-verified seed={seed} length={length}")
        if length == 3:
            append_progress(progress, "small-domain-gate passed")
    threshold = config["benchmark"]["threshold_savings"]
    reached = {}
    for case in cases:
        mm = {method: m["medians_ms"]["total_ms"] for method, m in case["methods"].items()}
        case["C_vs_A_savings"] = 1 - mm["C"] / mm["A"]
        case["C_vs_B_savings"] = 1 - mm["C"] / mm["B"]
        if case["length"] != 3:
            reached.setdefault(str(case["length"]), 0)
            reached[str(case["length"])] += int(case["C_vs_A_savings"] >= threshold)
    gate = {"seed_counts": reached, "passed": max(reached.values()) >= config["benchmark"]["threshold_seeds"]}
    summary = {"protocol": lock, "models": models, "cases": cases, "engineering_gate": gate}
    write_json(output / "summary.json", summary)
    append_progress(progress, f"formal-run-complete engineering-gate={gate['passed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--memory-worker", choices=METHODS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--length", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.memory_worker:
        print(json.dumps(memory_worker(args.memory_worker, args.model.read_bytes(), args.length)))
    elif args.output:
        run_protocol(args.output, args.resume)
    else:
        parser.error("--output is required")


if __name__ == "__main__":
    main()
