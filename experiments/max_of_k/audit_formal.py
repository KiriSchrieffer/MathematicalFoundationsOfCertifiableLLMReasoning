"""Read-only, standard-library replay of the formal Max-of-K results."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import statistics
import struct
import sys

# Keep a direct CLI invocation read-only even without Python's -B flag.
sys.dont_write_bytecode = True
if __package__:
    from .formal_checker import check
else:
    from formal_checker import check


HERE = Path(__file__).resolve().parent
METHODS = ("A", "B", "C")
SOURCE_NAMES = {
    "protocol.json", "PROTOCOL.md", "run.py", "formal_run.py",
    "formal_checker.py", "test_formal_checker.py", "diagnose.py",
}
AUDIT_FIELDS = (
    "x0", "x1", "x2", "spec_answer", "exact_prediction", "target_gap_numerator",
    "target_gap_denominator", "prediction_error", "top_tie", "target_tie", "low_positive_gap",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_pairs(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def invalid_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def parse(raw):
    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def read_json(path):
    return parse(path.read_bytes())


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def equal_float(a, b):
    return finite_number(a) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def verify_protocol(output, summary):
    lock = read_json(output / "protocol-lock.json")
    require(summary["protocol"] == lock, "summary and protocol lock disagree")
    hashes = lock["files_sha256"]
    require(set(hashes) == SOURCE_NAMES, "incomplete or unexpected locked source list")
    for name in sorted(SOURCE_NAMES):
        require(hashes[name] == sha256((HERE / name).read_bytes()), f"source hash mismatch: {name}")
    raw = (output / "protocol.json").read_bytes()
    require(sha256(raw) == hashes["protocol.json"] == lock["protocol_sha256"], "protocol hash mismatch")
    env = lock["environment"]
    require(env["device"] == "CPU" and env["torch_threads"] == env["torch_interop_threads"] == 1,
            "execution environment does not report the locked single-thread CPU setup")
    require(env["numeric_thread_environment"] == {
        "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }, "numeric thread environment does not match the lock")
    config = parse(raw)
    require(config["protocol_id"] == "phase2-max-of-k-v2", "unsupported protocol")
    require(config["architecture"]["vocab"] == 8 and config["domain"]["lengths"] == [3, 4, 5]
            and config["training"]["model_seeds"] == [17, 29, 43], "unexpected replay domain")
    return config


def verify_model(model, vocab, scale):
    require(type(model["vocab"]) is int and model["vocab"] == vocab
            and type(model["scale"]) is int and model["scale"] == scale, "wrong model vocabulary or scale")
    for name in ("score_ticks", "skip", "value"):
        matrix = model[name]
        require(len(matrix) == vocab and all(
            len(row) == vocab and all(type(value) is int for value in row) for row in matrix
        ), f"invalid {name} matrix")
    require(all(-20 <= tick <= 20 for row in model["score_ticks"] for tick in row),
            "attention score ticks outside the export range")


def verify_checkpoints(output, summary, config):
    training = config["training"]
    seeds = training["model_seeds"]
    vocab = config["architecture"]["vocab"]
    scale = config["model_semantics"]["scale"]
    require(set(summary["models"]) == {str(seed) for seed in seeds}, "summary has wrong model keys")
    models = {}
    for seed in seeds:
        meta = read_json(output / f"checkpoint-{seed}.json")
        require(meta == summary["models"][str(seed)], f"checkpoint/summary mismatch: seed {seed}")
        raw = (output / f"model-{seed}.json").read_bytes()
        weights = (output / f"training-weights-{seed}.npz").read_bytes()
        require(sha256(raw) == meta["model_sha256"], f"model hash mismatch: seed {seed}")
        require(sha256(weights) == meta["weights_sha256"], f"weights hash mismatch: seed {seed}")
        for split in ("training", "calibration", "holdout"):
            count = meta[f"float_{split}_correct"]
            require(type(count) is int and 0 <= count <= training[f"{split}_count"],
                    f"invalid floating-point split accuracy: seed {seed}, {split}")
        require(type(meta["score_entries_clipped"]) is int and 0 <= meta["score_entries_clipped"] <= vocab**2,
                f"invalid clipped score count: seed {seed}")
        require(finite_number(meta["train_seconds"]) and meta["train_seconds"] > 0,
                f"invalid training duration: seed {seed}")
        model = parse(raw)
        verify_model(model, vocab, scale)
        models[seed] = raw, model
    return models


def scalar_logits(model, tokens, dyadic_weights, values=None):
    query = tokens[-1]
    weights = [dyadic_weights[query][token] for token in tokens]
    normalizer = sum(weights)
    values = model["value"] if values is None else values
    numerators = [
        normalizer * bias + sum(weight * values[token][cls] for weight, token in zip(weights, tokens))
        for cls, bias in enumerate(model["skip"][query])
    ]
    return numerators, normalizer


def target_gap(numerators, target):
    return numerators[target] - max(value for cls, value in enumerate(numerators) if cls != target)


def proof_claims(output, case, raw, rank):
    claims = {}
    seed, length = case["seed"], case["length"]
    for method in ("B", "C"):
        report = case["methods"][method]
        proof_raw = (output / f"proof-{method}-{seed}-k{length}.json").read_bytes()
        require(sha256(proof_raw) == report["proof_sha256"] and len(proof_raw) == report["proof_bytes"],
                f"proof digest or length mismatch: {method}, seed {seed}, K={length}")
        proof = parse(proof_raw)
        require(proof["method"] == method and proof["length"] == length, f"wrong proof header: {method}")
        reported_count = report["certificate_inputs"]
        require(check(raw, proof_raw) == reported_count, f"proof replay count mismatch: {method}")
        if method == "C":
            require(len(proof["right"]) == rank, "wrong C rank")
            require(all(g["margin_units"] == 2 * g["eps_units"] + 1 for g in proof["groups"]),
                    "C used a margin other than the frozen threshold")
        claims[method] = proof
    return claims


def exhaustive_replay(model, length, claims):
    """Rebuild predictions and both sets of certifiable groups from scalar inputs."""
    vocab = model["vocab"]
    # Use fixed dyadic units for all queries. Convert units only for the K=3 CSV.
    weights = [[2 ** (tick + 20) for tick in row] for row in model["score_ticks"]]
    proxy = [[sum(a * b for a, b in zip(row, column)) for column in zip(*claims["C"]["right"])]
             for row in claims["C"]["left"]]
    residuals = [max(abs(a - b) for a, b in zip(actual, approx))
                 for actual, approx in zip(model["value"], proxy)]
    digest = hashlib.sha256()
    rows = []
    sizes = {method: Counter() for method in ("B", "C")}
    b_nonpositive = set()
    c_nonpositive = set()
    c_extrema = {}
    correct = 0
    low_positive = 0
    minimum = None
    for tokens in product(range(vocab), repeat=length):
        target, query = max(tokens), tokens[-1]
        scores, normalizer = scalar_logits(model, tokens, weights)
        prediction = scores.index(max(scores))
        gap = target_gap(scores, target)
        denominator = normalizer * model["scale"]
        digest.update(struct.pack("<q", prediction))
        correct += int(prediction == target)
        low_positive += int(0 < gap <= denominator)
        if minimum is None or gap * minimum[1] < minimum[0] * denominator:
            minimum = gap, denominator, tokens

        b_key = (target, query, sum(token < target for token in tokens[:-1]))
        c_key = (target, query, tokens.index(target))
        sizes["B"][b_key] += 1
        sizes["C"][c_key] += 1
        if gap <= 0:
            b_nonpositive.add(b_key)
            c_nonpositive.add(c_key)
        c_scores, _ = scalar_logits(model, tokens, weights, proxy)
        margin = target_gap(c_scores, target) // normalizer
        eps = max(residuals[token] for token in tokens)
        if c_key in c_extrema:
            old_margin, old_eps = c_extrema[c_key]
            margin, eps = min(margin, old_margin), max(eps, old_eps)
        c_extrema[c_key] = margin, eps

        if length == 3:
            unit = min(weights[query])
            flags = (prediction != target, scores.count(scores[prediction]) > 1,
                     gap == 0, 0 < gap <= denominator)
            rows.append((*tokens, target, prediction, gap // unit, denominator // unit, *map(int, flags)))

    expected_b = set(sizes["B"]) - b_nonpositive
    expected_c = {key for key, (margin, eps) in c_extrema.items() if margin > 2 * eps}
    observed_b = {tuple(g["key"]) for g in claims["B"]["groups"]}
    observed_c = {tuple(g["key"]): g["eps_units"] for g in claims["C"]["groups"]}
    require(expected_b == observed_b, "B groups differ from the exhaustive strict-margin partition")
    require(expected_c == set(observed_c), "C groups differ from the exhaustive proxy-margin partition")
    require(all(eps == c_extrema[key][1] for key, eps in observed_c.items()),
            "C residual claims differ from exact group maxima")
    require(not (set(observed_c) & c_nonpositive), "C proof covers an input without a strict full-model margin")
    counts = {
        method: (sum(sizes[method][key] for key in keys),
                 sum(sizes[method][key] > 1 for key in keys))
        for method, keys in (("B", observed_b), ("C", observed_c))
    }
    numerator, denominator, witness = minimum
    gap = Fraction(numerator, denominator)
    margins = {"minimum_numerator": gap.numerator, "minimum_denominator": gap.denominator,
               "minimum_witness": witness, "low_positive_count": low_positive}
    return digest.hexdigest(), correct, rows, counts, margins


def verify_csv(output, case, expected_rows):
    with (output / f"audit-{case['seed']}-k3.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        require(next(reader, None) == list(AUDIT_FIELDS), "unexpected K=3 CSV fields")
        actual = [tuple(map(int, row)) for row in reader]
    require(actual == expected_rows, f"K=3 CSV differs from scalar replay: seed {case['seed']}")
    flag_counts = {name: sum(row[i] for row in expected_rows)
                   for i, name in enumerate(AUDIT_FIELDS[-4:], len(AUDIT_FIELDS) - 4)}
    require(case["scalar_audit"] == flag_counts, "K=3 scalar totals differ from replay")


def verify_timing_and_memory(report, method, repetitions, inputs):
    stages = ("prepare", "exhaustive") if method == "A" else ("generate", "check", "fallback")
    keys = {"total_ms", *stages}
    samples = report["timings"]
    require(len(samples) == repetitions and set(report["medians_ms"]) == keys, "wrong timing sample schema")
    for row in samples:
        require(set(row) == keys and all(finite_number(value) and value >= 0 for value in row.values())
                and row["total_ms"] > 0, "nonpositive total or invalid timing sample")
        require(row["total_ms"] + 1e-9 >= sum(row[stage] for stage in stages), "timing phases exceed total")
    for key in keys:
        require(equal_float(report["medians_ms"][key], statistics.median(row[key] for row in samples)),
                f"incorrect computed median for {key}")
    memory = report["memory"]
    require(memory["validated_inputs"] == inputs, "memory subprocess did not complete the input domain")
    for name in ("windows_peak_working_set_bytes", "working_set_before_bytes",
                 "lifetime_peak_before_bytes", "peak_traced_allocated_bytes"):
        require(type(memory[name]) is int and memory[name] > 0, f"missing memory measurement: {name}")
    require(memory["windows_peak_working_set_bytes"] >= memory["lifetime_peak_before_bytes"]
            >= memory["working_set_before_bytes"], "inconsistent peak working set measurements")


def verify_integer_bound(model, length, report, need_exact_kernel):
    if not need_exact_kernel:
        require(report["exact_bound_units"] is None and report["integer_dtype"] is None,
                "unexpected exact table configuration for empty fallback")
        return
    limit = 0
    vocab = model["vocab"]
    for query, row in enumerate(model["score_ticks"]):
        weights = [2 ** (tick - min(row)) for tick in row]
        for cls, bias in enumerate(model["skip"][query]):
            magnitudes = [abs(w * (bias + x[cls])) for w, x in zip(weights, model["value"])]
            limit = max(limit, magnitudes[query] + (length - 1) * max(magnitudes))
    dtype = "int64" if limit < 2**63 else "object"
    require(report["exact_bound_units"] == limit and report["integer_dtype"] == dtype,
            f"reported exact accumulator bound or dtype is incorrect (expected {limit}, {dtype})")


def expect_rejection(raw, proof_raw, label):
    try:
        check(raw, proof_raw)
    except ValueError as error:
        return str(error)
    raise ValueError(f"checker accepted adversarial input: {label}")


def replay_mutations(raw, proof):
    def encode(obj):
        return json.dumps(obj, allow_nan=False).encode("utf-8")

    def reject(groups, label):
        return expect_rejection(raw, encode({**proof, "groups": groups}), label)

    rejected = {"wrong_model_bytes": expect_rejection(raw + b" ", encode(proof), "wrong model bytes")}
    groups = proof["groups"]
    if groups:
        example = groups[0]
        rejected["missing_competitor"] = reject(
            [{**example, "competitors": example["competitors"][:-1]}], "missing competitor"
        )
        rejected["duplicate_group"] = reject([example, example], "duplicate group")
        if proof["method"] == "C":
            rejected["overstated_margin"] = reject([{**example, "margin_units": 10**30}], "overstated margin")
            eligible = next((candidate for candidate in groups if candidate["eps_units"] > 0), None)
            if eligible is not None:
                rejected["understated_residual"] = reject(
                    [{**eligible, "eps_units": eligible["eps_units"] - 1}], "understated residual"
                )
    return rejected


def verify_negative_witness(output):
    witness_dir = output / "negative-witness"
    witness = read_json(witness_dir / "witness.json")
    raw = (witness_dir / "model.json").read_bytes()
    model = parse(raw)
    verify_model(model, 3, 65536)
    tokens = tuple(witness["input"])
    require(len(tokens) == 3 and all(type(t) is int and 0 <= t < 3 for t in tokens),
            "invalid negative witness input")
    weights = [[2 ** (tick + 20) for tick in row] for row in model["score_ticks"]]
    logits, normalizer = scalar_logits(model, tokens, weights)
    target, winner = max(tokens), logits.index(max(logits))
    require(target == witness["target"] != winner == witness["winner"]
            and [str(Fraction(z, normalizer)) for z in logits] == witness["exact_logits"],
            "negative witness does not independently exhibit the claimed wrong result")
    for method in ("B", "C"):
        proof_raw = (witness_dir / f"omitted-{method}.json").read_bytes()
        proof = parse(proof_raw)
        index = sum(t < target for t in tokens[:-1]) if method == "B" else tokens.index(target)
        group, = proof["groups"]
        included = group["competitors"]
        require(proof["method"] == method and proof["length"] == 3
                and proof["model_sha256"] == sha256(raw) and group["key"] == [target, tokens[-1], index]
                and included and winner not in included and all(logits[target] > logits[c] for c in included),
                "saved mutation does not hide a winning omitted class")
        require(expect_rejection(raw, proof_raw, f"negative witness {method}") == witness["rejected"][method],
                f"negative witness rejection mismatch: {method}")
    return witness


def verify_case(output, config, case, model_data):
    seed, length = case["seed"], case["length"]
    case_file = read_json(output / f"case-{seed}-k{length}.json")
    savings_keys = {"C_vs_A_savings", "C_vs_B_savings"}
    require(case_file == {k: value for k, value in case.items() if k not in savings_keys},
            "summary disagrees with the standalone case record")
    raw, model = model_data
    inputs = model["vocab"] ** length
    require(case["input_count"] == inputs and set(case["methods"]) == set(METHODS), "wrong domain or methods")
    claims = proof_claims(output, case, raw, config["model_semantics"]["gate_rank"])
    prediction_hash, correct, rows, counts, margins = exhaustive_replay(model, length, claims)
    if length == 3:
        verify_csv(output, case, rows)
    for method, report in case["methods"].items():
        covered, batches = counts.get(method, (0, 0))
        direct = inputs - covered
        require(report["prediction_sha256"] == prediction_hash, f"{method} prediction digest mismatch")
        require(report["correct"] == correct and equal_float(report["accuracy"], correct / inputs),
                f"{method} reported correctness mismatch")
        require(report["certificate_inputs"] == covered and report["direct_inputs"] == direct
                and report["fallback_inputs"] == (direct if method != "A" else 0)
                and report["batches_with_more_than_one_input"] == batches
                and equal_float(report["certificate_fraction"], covered / inputs), f"{method} coverage mismatch")
        require(report["false_accepts"] == report["unknown_inputs"] == report["prediction_disagreements"] == 0,
                f"{method} reports unresolved or inconsistent certification")
        require(method != "A" or report["proof_bytes"] == 0, "method A unexpectedly reports a proof")
        verify_timing_and_memory(report, method, config["benchmark"]["repetitions"], inputs)
        verify_integer_bound(model, length, report, direct > 0)
        if length == 3 and method in claims:
            require(report["rejected_mutations"] == replay_mutations(raw, claims[method]),
                    f"{method} K=3 adversarial results differ from replay")
    medians = {method: report["medians_ms"]["total_ms"] for method, report in case["methods"].items()}
    for comparison in ("A", "B"):
        require(equal_float(case[f"C_vs_{comparison}_savings"], 1 - medians["C"] / medians[comparison]),
                f"C vs {comparison} savings mismatch")
    return {"seed": seed, "length": length, "inputs": inputs, "correct": correct,
            "certified": {method: count for method, (count, _) in counts.items()},
            "target_margins": margins,
            "C_vs_A_savings": case["C_vs_A_savings"], "C_vs_B_savings": case["C_vs_B_savings"]}


def verify_progress(output, seeds, engineering_passed):
    log = (output / "progress.log").read_text(encoding="utf-8").splitlines()
    short_cases = {f"case-verified seed={seed} length=3" for seed in seeds}
    observed = set()
    small_domain_passed = False
    for line in log:
        if line in short_cases:
            observed.add(line)
        elif line == "small-domain-gate passed":
            require(observed == short_cases, "small-domain gate precedes case verification")
            small_domain_passed = True
        elif line.startswith("benchmark-start ") and not line.endswith("length=3"):
            require(small_domain_passed, "expanded timing began before the small-domain gate")
    require(small_domain_passed, "no completed small-domain gate recorded")
    require(log[-1] == f"formal-run-complete engineering-gate={engineering_passed}",
            "missing or inconsistent terminal run marker")
    require(not list(output.glob("failure-*.json")), "formal run contains a failure artifact")


def audit(output):
    summary = read_json(output / "summary.json")
    config = verify_protocol(output, summary)
    models = verify_checkpoints(output, summary, config)
    seeds, lengths = config["training"]["model_seeds"], config["domain"]["lengths"]
    expected = set(product(seeds, lengths))
    cases = {(case["seed"], case["length"]): case for case in summary["cases"]}
    require(set(cases) == expected and len(cases) == len(summary["cases"]), "missing or duplicate formal cases")
    require({path.name for path in output.glob("case-*-k*.json")} ==
            {f"case-{seed}-k{length}.json" for seed, length in expected}, "wrong standalone case inventory")
    checked = []
    for (seed, length), case in sorted(cases.items()):
        try:
            checked.append(verify_case(output, config, case, models[seed]))
        except (OSError, ValueError, TypeError, IndexError, KeyError) as error:
            raise ValueError(f"seed {seed}, K={length}: {error}") from error
    threshold = config["benchmark"]["threshold_savings"]
    seed_counts = {str(length): sum(case["length"] == length and case["C_vs_A_savings"] >= threshold
                                   for case in checked) for length in lengths if length != 3}
    passed = max(seed_counts.values()) >= config["benchmark"]["threshold_seeds"]
    gate = {"seed_counts": seed_counts, "passed": passed}
    require(summary["engineering_gate"] == gate, "reported engineering gate differs from timed samples")
    verify_progress(output, seeds, passed)
    witness = verify_negative_witness(output)
    return {"verified_cases": len(checked), "scalar_predictions": sum(c["inputs"] for c in checked),
            "proofs_replayed": 2 * len(checked), "memory_subprocess_records": 3 * len(checked),
            "timing_samples": 3 * len(checked) * config["benchmark"]["repetitions"],
            "small_domain_gate": True, "engineering_gate": gate, "negative_witness": witness, "cases": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=HERE / "results" / "phase2-formal")
    args = parser.parse_args()
    try:
        report = audit(args.results)
    except (OSError, ValueError, TypeError, IndexError, KeyError, ArithmeticError) as error:
        parser.exit(1, f"audit failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
