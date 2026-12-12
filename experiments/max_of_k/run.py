"""Train and benchmark certifiable Max-of-K on a fixed integer export, on CPU."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
from torch import nn

from checker import check


VOCAB = 8
WIDTH = 12
SEEDS = (17, 29, 43)
SCALE = 65536
RANK = 4
BATCH = 1024
STEPS = 700


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.query = nn.Linear(WIDTH, 4, bias=False)
        self.key = nn.Linear(WIDTH, 4, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.readout = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, tokens):
        h = self.embedding(tokens)
        last = h[:, -1]
        scores = (self.query(last)[:, None, :] * self.key(h)).sum(-1) / 2
        weighted = (scores.softmax(dim=-1)[:, :, None] * self.value(h)).sum(dim=1)
        return self.readout(last + weighted)


def encode_json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("utf-8")


def train(seed):
    torch.manual_seed(seed)
    model = Attention()
    x = torch.from_numpy(all_tokens(3))
    y = x.max(dim=1).values
    order = np.random.default_rng(1024).permutation(len(x))
    train_ids = torch.from_numpy(order[:384])
    opt = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.002)
    for _ in range(STEPS):
        batch = train_ids[torch.randint(len(train_ids), (128,))]
        loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h = model.embedding.weight
        raw_ticks = torch.round((model.query(h) @ model.key(h).T) / (2 * math.log(2)))
        ticks = raw_ticks.clamp(-20, 20).to(torch.int64)
        frozen = {
            "vocab": VOCAB,
            "scale": SCALE,
            "score_ticks": ticks.tolist(),
            "skip": torch.round(model.readout(h) * SCALE).to(torch.int64).tolist(),
            "value": torch.round(model.readout(model.value(h)) * SCALE).to(torch.int64).tolist(),
        }
        comparison = {
            "score_entries_clipped": int((raw_ticks != ticks).sum()),
            "float_training_correct": int((model(x[order[:384]]).argmax(-1) == y[order[:384]]).sum()),
            "float_calibration_correct": int((model(x[order[384:448]]).argmax(-1) == y[order[384:448]]).sum()),
            "float_holdout_correct": int((model(x[order[448:]]).argmax(-1) == y[order[448:]]).sum()),
        }
    return model, frozen, comparison


def all_tokens(length):
    return np.indices((VOCAB,) * length, dtype=np.int64).reshape(length, -1).T


def checkpoint_arrays(model):
    ticks = np.array(model["score_ticks"], dtype=np.int64)
    weights = np.left_shift(1, ticks - ticks.min(axis=1, keepdims=True))
    skip = np.array(model["skip"], dtype=np.int64)
    value = np.array(model["value"], dtype=np.int64)
    return weights, skip, value


def contributions(weights, skip, value, length, residual=0):
    """Use fast int64 where safe, with a Python-int path for wide score ranges."""
    magnitude = int(np.abs(skip).max()) + int(np.abs(value).max()) + residual
    # Factor 2 covers competitor differences as well as the residual penalty.
    if 2 * length * int(weights.max()) * magnitude >= 2**63:
        weights, skip, value = (a.astype(object) for a in (weights, skip, value))
    return weights[:, :, None] * (skip[:, None, :] + value[None, :, :])


def numerators(tokens, table):
    return np.concatenate([
        table[batch[:, -1, None], batch].sum(axis=1)
        for offset in range(0, len(tokens), BATCH)
        if len(batch := tokens[offset:offset + BATCH])
    ])


def audit_oracle(model, length):
    tokens = all_tokens(length)
    w, s, v = checkpoint_arrays(model)
    nums = numerators(tokens, contributions(w, s, v, length))
    truth = tokens.max(axis=1)
    pred = nums.argmax(axis=1)
    targets = nums[np.arange(len(tokens)), truth]
    competitors = nums.copy()
    competitors[np.arange(len(tokens)), truth] = int(nums.min()) - 1
    denoms = w[tokens[:, -1, None], tokens].sum(axis=1) * SCALE
    return tokens, pred, truth, targets - competitors.max(axis=1), denoms


def bounds_for_first(maximum, last, first, length):
    if first == length - 1:
        if last != maximum:
            return None
        ranges = [range(maximum)] * (length - 1) + [range(last, last + 1)]
    else:
        ranges = ([range(maximum)] * first + [range(maximum, maximum + 1)]
                  + [range(maximum + 1)] * (length - first - 2)
                  + [range(last, last + 1)])
    return ranges if all(ranges) else None


def certificate_partition(length):
    for m in range(VOCAB):
        for q in range(m + 1):
            for first in range(length):
                if ranges := bounds_for_first(m, q, first, length):
                    yield (m, q, first), ranges


def count_partition(length):
    for m in range(VOCAB):
        for q in range(m + 1):
            for count in range(length - int(q < m)):
                if count == 0 or m > 0:
                    yield m, q, count


def expand_ranges(ranges):
    starts = np.array([r.start for r in ranges], dtype=np.int64)
    return np.indices(tuple(len(r) for r in ranges), dtype=np.int64).reshape(len(ranges), -1).T + starts


def fallback(length, ranges, accepted, model):
    if not ranges:
        return accepted, 0
    tokens = np.concatenate([expand_ranges(group) for group in ranges])
    table = contributions(*checkpoint_arrays(model), length)
    pred = numerators(tokens, table).argmax(axis=1)
    ids = np.ravel_multi_index(tokens.T, (VOCAB,) * length)
    return (accepted, ids, pred), len(ids)


def count_baseline(model, length):
    """Position-free specialization of the per-count extremal sign test."""
    table = contributions(*checkpoint_arrays(model), length)
    accepted, failed = [], []
    for m, q, count in count_partition(length):
        margin = table[q, :, m, None] - table[q]
        lower = (length - 1 - count) * margin[m] + margin[q]
        if count:
            lower = lower + count * margin[:m].min(axis=0)
        if (lower[np.arange(VOCAB) != m] > 0).all():
            accepted.append((m, q, count))
        else:
            for positions in itertools.combinations(range(length - 1), count):
                ranges = [range(m) if i in positions else range(m, m + 1) for i in range(length - 1)]
                failed.append(ranges + [range(q, q + 1)])
    partition, checked = fallback(length, failed, accepted, model)
    certified = sum(math.comb(length - 1, c) * m**c for m, _, c in accepted)
    return partition, checked, certified


def proxy_rank(value):
    # Select factors from the learned value/readout table, without comparing validation outcomes.
    u, sing, v = np.linalg.svd(value.astype(float) / SCALE, full_matrices=False)
    factor = np.sqrt(sing[:RANK] * SCALE)
    return (np.rint(u[:, :RANK] * factor).astype(np.int64),
            np.rint(factor[:, None] * v[:RANK]).astype(np.int64))


def reduced_pipeline(model, raw, length):
    weights, skip, value = checkpoint_arrays(model)
    left, right = proxy_rank(value)
    proxy = left @ right
    residual_by_token = np.abs(value - proxy).max(axis=1)
    table = contributions(weights, skip, proxy, length, int(residual_by_token.max()))
    weights = weights.astype(object) if table.dtype == object else weights
    accepted, failed = [], []
    for (m, q, first), ranges in certificate_partition(length):
        # All tokens have values at most m; use the exact token union of this rectangle.
        eps = max(int(residual_by_token[r.start:r.stop].max()) for r in set(ranges))
        # Form exact competitor differences minus 2 epsilon times the common denominator.
        margins = table[q, :, m, None] - table[q] - 2 * weights[q, :, None] * eps
        minimum = sum(margins[r.start:r.stop].min(axis=0) for r in ranges)
        if (minimum[np.arange(VOCAB) != m] > 0).all():
            accepted.append((m, q, first))
        else:
            failed.append(ranges)
    proof = {"model_sha256": hashlib.sha256(raw).hexdigest(), "length": length,
             "left": left.tolist(), "right": right.tolist(), "groups": accepted}
    proof_bytes = encode_json(proof)
    verify_start = time.perf_counter()
    certified = check(raw, json.loads(proof_bytes))
    checker_s = time.perf_counter() - verify_start
    partition, checked = fallback(length, failed, accepted, model)
    if checked + certified != VOCAB**length:
        raise AssertionError("independent checker count and complement do not cover the domain")
    return partition, checked, certified, checker_s, proof_bytes


def expand_partition(partition, length, kind):
    """Outside timed runs, expand a compressed result and reject any overlap/gap."""
    if isinstance(partition, tuple):
        accepted, ids, pred = partition
    else:
        accepted = partition
        ids, pred = [], []
    result = np.full(VOCAB**length, -1, dtype=np.int64)
    for m, q, k in accepted:
        if kind == "first":
            groups = [bounds_for_first(m, q, k, length)]
        else:
            groups = [
                [range(m) if i in positions else range(m, m + 1) for i in range(length - 1)]
                + [range(q, q + 1)]
                for positions in itertools.combinations(range(length - 1), k)
            ]
        group = np.concatenate([expand_ranges(ranges) for ranges in groups])
        key = np.ravel_multi_index(group.T, (VOCAB,) * length)
        if (result[key] != -1).any():
            raise AssertionError("overlapping certificate groups")
        result[key] = m
    if len(ids):
        if len(ids) != len(np.unique(ids)) or (result[ids] != -1).any():
            raise AssertionError("fallback overlap")
        result[ids] = pred
    if (result < 0).any():
        raise AssertionError("coverage gap")
    return result


def benchmark(model, raw, length, repetitions):
    def baseline():
        tokens = all_tokens(length)
        table = contributions(*checkpoint_arrays(model), length)
        return numerators(tokens, table).argmax(axis=1)

    methods = {"exhaustive": baseline, "full_count": lambda: count_baseline(model, length),
               "reduced": lambda: reduced_pipeline(model, raw, length)}
    names = list(methods)
    samples = {key: [] for key in names}
    outputs = {name: fn() for name, fn in methods.items()}
    checker_samples = []
    for cycle in range(repetitions):
        # Rotate method order to reduce advantages from transient CPU state.
        for name in names[cycle % len(names):] + names[:cycle % len(names)]:
            start = time.perf_counter()
            outputs[name] = methods[name]()
            samples[name].append(1000 * (time.perf_counter() - start))
            if name == "reduced":
                checker_samples.append(1000 * outputs[name][3])
    comparisons = (("full_count", "count"), ("reduced", "first"))
    oracle = audit_oracle(model, length)
    if not np.array_equal(outputs["exhaustive"], oracle[1]):
        raise AssertionError("disagreement in direct integer evaluation")
    for name, kind in comparisons:
        if not np.array_equal(expand_partition(outputs[name][0], length, kind), oracle[1]):
            raise AssertionError(f"{name} disagrees with exhaustive predictions")
    peaks = {}
    for name, method in methods.items():
        tracemalloc.start()
        try:
            method()
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    summary = {"length": length, "inputs": VOCAB**length,
               "correct": int((oracle[1] == oracle[2]).sum()), "zero_target_margin": int((oracle[3] == 0).sum()),
               "allocation_peak_bytes": peaks,
               "median_ms": {name: statistics.median(values) for name, values in samples.items()},
               "timing_samples_ms": samples, "checker_median_ms": statistics.median(checker_samples),
               "reduced_proof_bytes": len(outputs["reduced"][4])}
    w, s, v = checkpoint_arrays(model)
    left, right = proxy_rank(v)
    proxy = left @ right
    summary["integer_dtype"] = {
        "exhaustive_and_full_count": str(contributions(w, s, v, length).dtype),
        "reduced_grouping": str(contributions(w, s, proxy, length, int(np.abs(v - proxy).max())).dtype),
    }
    for name, _ in comparisons:
        summary[name] = {"fallback": outputs[name][1], "certified": outputs[name][2]}
        if outputs[name][1] + outputs[name][2] != VOCAB**length:
            raise AssertionError("reported count mismatch")
    return summary, oracle, outputs["reduced"][4]


def verify_pilot_arithmetic(model, oracle):
    tokens, pred, _, margins, denoms = oracle
    for xs, actual, margin, denom in zip(tokens.tolist(), pred.tolist(), margins.tolist(), denoms.tolist()):
        q, m = xs[-1], max(xs)
        ticks = model["score_ticks"][q]
        w = [2 ** (ticks[t] - min(ticks)) for t in xs]
        logits = [
            sum(a * model["value"][t][c] for a, t in zip(w, xs)) + sum(w) * model["skip"][q][c]
            for c in range(VOCAB)
        ]
        if actual != logits.index(max(logits)) or denom != SCALE * sum(w):
            raise AssertionError("scalar and batched exact semantics disagree")
        if margin != logits[m] - max(z for c, z in enumerate(logits) if c != m):
            raise AssertionError("audit margin does not match scalar arithmetic")
    return len(tokens)


def adversarial_checks(raw, proof_bytes):
    proof = json.loads(proof_bytes)
    check(raw, proof)
    refused = []
    bad = [
        ("hash", {**proof, "model_sha256": "00" * 32}),
        ("empty_group", {**proof, "groups": [[0, 0, 1]]}),
    ]
    if proof["groups"]:
        bad.append(("duplicate_group", {**proof, "groups": proof["groups"] + proof["groups"][:1]}))
    # Valid hash and well-formed group, but an all-zero model/proxy has no positive margin.
    flat = json.loads(raw)
    flat["skip"] = flat["value"] = [[0] * VOCAB for _ in range(VOCAB)]
    flat_raw = encode_json(flat)
    flat_proof = {**proof, "model_sha256": hashlib.sha256(flat_raw).hexdigest(),
                  "left": [[0] * RANK for _ in range(VOCAB)], "groups": [[0, 0, 0]]}
    try:
        check(flat_raw, flat_proof)
    except ValueError:
        refused.append("zero_margin")
    else:
        raise AssertionError("checker accepted a group without strict margin")
    for name, candidate in bad:
        try:
            check(raw, candidate)
        except ValueError:
            refused.append(name)
        else:
            raise AssertionError(f"checker accepted tampered {name}")
    return refused


def write_pilot(path, oracle):
    tokens, pred, truth, margins, denoms = oracle
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x0", "x1", "x2", "predicted", "target", "margin_numerator", "margin_denominator"])
        writer.writerows((*xs, a, b, margin, denom)
                         for xs, a, b, margin, denom in zip(tokens, pred, truth, margins, denoms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for checkpoints and results")
    parser.add_argument("--repetitions", type=int, default=9)
    args = parser.parse_args()
    if args.repetitions < 3:
        parser.error("use at least three repetitions")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "torch": str(torch.__version__), "numpy": np.__version__, "threads": 1,
                              "processor": platform.processor(), "device": "CPU"},
              "config": {"seed": list(SEEDS), "rank": RANK, "steps": STEPS, "split_seed": 1024,
                         "train": 384, "calibration": 64, "holdout": 64,
                         "batch": BATCH, "repetitions": args.repetitions},
              "models": {}}
    frozen = {}
    for seed in SEEDS:
        start = time.perf_counter()
        trainer, model, observations = train(seed)
        observations["train_seconds"] = time.perf_counter() - start
        raw = encode_json(model)
        (out / f"model-{seed}.json").write_bytes(raw)
        np.savez(out / f"training-weights-{seed}.npz",
                 **{key: value.numpy() for key, value in trainer.state_dict().items()})
        frozen[seed] = model, raw
        report["models"][str(seed)] = {**observations, "model_sha256": hashlib.sha256(raw).hexdigest(),
                                       "benchmarks": []}
    for length in (3, 4, 5):
        for seed, (model, raw) in frozen.items():
            summary, oracle, proof = benchmark(model, raw, length, args.repetitions)
            (out / f"proof-{seed}-k{length}.json").write_bytes(proof)
            if length == 3:
                write_pilot(out / f"audit-{seed}-k3.csv", oracle)
                summary["scalar_integer_crosschecks"] = verify_pilot_arithmetic(model, oracle)
                summary["rejected_adversarial_cases"] = adversarial_checks(raw, proof)
            report["models"][str(seed)]["benchmarks"].append(summary)
            print(json.dumps({"seed": seed, **{k: v for k, v in summary.items() if k != "timing_samples_ms"}}),
                  flush=True)
        (out / "summary.json").write_bytes(encode_json(report))
    successes = {
        str(k): sum(r["median_ms"]["reduced"] <= 0.8 * r["median_ms"]["exhaustive"]
                    for m in report["models"].values() for r in m["benchmarks"] if r["length"] == k)
        for k in (4, 5)
    }
    report["gate"] = {"seeds_with_at_least_20_percent_reduction": successes,
                      "enter_mod7": max(successes.values()) >= 2}
    (out / "summary.json").write_bytes(encode_json(report))


if __name__ == "__main__":
    main()
