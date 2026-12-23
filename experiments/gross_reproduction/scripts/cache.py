"""Audit the authors' CSVs and reconstruct arXiv:2406.11779v14 Tables 1-5 (R1).

No inference, downloads, pickle deserialization or upstream imports.
Run from experiments/gross_reproduction. Only missing outputs are created.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import statistics
from decimal import Decimal
from pathlib import Path


# Transcribed (mean, SD) as printed. Keep trailing zeroes to audit rounding.
# Row order is identical to that of table_groups(). These are never used in
# selecting strategies or deciding which seed to include.
PAPER = {
    (4, 64):   "0.9992/0.0015 0.9531/0.0087 0.702/0.033 0.349/0.080 0.675/0.035 0.284/0.072 0.633/0.062 3.38e-6/0.06e-6 0.610/0.060 3.38e-6/0.06e-6 0.316/0.037 0.283/0.036",
    (5, 64):   "0.9990/0.0018 0.941/0.011 0.705/0.031 0.405/0.073 0.682/0.033 0.335/0.066 0.649/0.055 4.8e-8/0.1e-8 0.628/0.053 4.8e-8/0.1e-8 0.354/0.034 0.335/0.033",
    (10, 64):  "0.9988/0.0013 0.914/0.021 0.674/0.028 0.539/0.061 0.657/0.028 0.469/0.059 0.639/0.032 0e-12/100e-12 0.625/0.031 2.9e-17/0.1e-17 0.392/0.030 0.390/0.028",
    (10, 128): "0.9972/0.0031 0.882/0.012 0.622/0.031 0.390/0.070 0.594/0.035 0.320/0.053 0.607/0.031 5.4e-20/0.2e-20 0.595/0.030 5.4e-20/0.2e-20 0.350/0.029 0.384/0.025",
    (20, 64):  "0.995/0.015 0.884/0.040 0.561/0.043 0.486/0.060 0.547/0.043 0.431/0.060 0.538/0.043 1.0e-4/6.0e-4 0.526/0.041 1.0e-4/5.0e-4 0.322/0.035 0.321/0.035",
}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def table_groups():
    """Translate perf-numbers-defs.tex:115-137 and upstream's complexity filters."""
    eu_full = ("GlobalMaxDiffExact", "MaxDiffExact")
    eu_low = ("MaxDiff", "MeanQueryMaxDiff", "SvdQueryMaxDiff")
    drop = "DropAverageQueryPerOutputLogitReasoning"
    mean = "MeanQueryDiff"
    exact = "ExactEqkeMaxDiffExact"
    qk_full = (exact, "MaxDiffExact")
    qk_low = ("MaxDiff", "MaxDiffSubproduct", "MeanMaxDiff", "MeanMaxDiffSubproduct", "Svd")
    qk_quad = ("MaxDiffSubproductRecursive", "MeanMaxDiffSubproductRecursive",
               "MeanRecursiveMaxDiffSubproductRecursive")

    def family(eu, qk, attention=(drop, mean)):
        return sorted(f"EUPU{e}Attn{a}AttnErr{q}" for e, a, q in itertools.product(eu, attention, qk))

    groups = {
        "Brute": ["Brute"],
        "Cubic": ["Cubic"],
        "SubCubic": sorted(family(eu_full, qk_full + qk_low + qk_quad) + family(eu_low, qk_full)),
        "NoMean": family(("MaxDiffExact",), (exact,), (drop,)),
        "LowQK": family(eu_full, qk_low),
        "SvdQK": family(("MaxDiffExact",), ("Svd",), (drop,)),
        "LowEU": family(eu_low, qk_full),
        "SvdEU": family(("SvdQueryMaxDiff",), (exact,), (mean,)),
        "LowBoth": family(eu_low, qk_low),
        "SvdBoth": family(("SvdQueryMaxDiff",), ("Svd",), (mean,)),
        "QuadQK": family(eu_full, qk_quad),
        "QuadBoth": family(eu_low, qk_quad),
    }
    require(list(map(len, groups.values())) == [1, 1, 52, 1, 20, 1, 12, 1, 30, 1, 12, 18],
            "unexpected Table 1 group sizes")
    return groups


def reseed(seed, name):
    data = json.dumps([seed, name], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.md5(data).digest()[:3], "little") << 8


def integer(text):
    x = Decimal(text)
    require(x.is_finite() and int(x) == x and x >= 0, text)
    return int(x)


def in_printed_interval(number, label):
    """Literal half a unit in the last place, even for ambiguous scientific notation."""
    target = Decimal(label)
    return abs(Decimal(str(number)) - target) <= Decimal(5).scaleb(target.as_tuple().exponent - 1)


def verified_rows(k, v, kind, tree):
    raw = Path(f"data/{k}-{v}-{kind}.csv").read_bytes()
    suffix = "_d_vocab_128" if v == 128 else ""
    src = f"all-models{suffix}-{kind}-values.csv"
    blob = next(i for i in tree["tree"] if i["path"] == src)
    require(hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == blob["sha"], src)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def run_one(k, v, seeds, groups):
    n = v**k
    tree = json.loads(Path(f"upstream/max_of_{k}_all_models.json").read_bytes())
    weights = json.loads(Path(f"models/{k}-{v}.json").read_bytes())["models"]
    require({int(x) for x in weights} == seeds, "weight manifest seed mismatch")
    inputs = {kind: verified_rows(k, v, kind, tree)
              for kind in ("train", "brute-force", "cubic", "subcubic")}
    values = {s: {} for s in seeds}
    train = {}
    sample_counts = set()
    for kind, rows in inputs.items():
        require(len(rows) == len(seeds) * (100 if kind == "subcubic" else 1), (k, v, kind))
        for row in rows:
            seed = integer(row["seed"])
            context = (k, v, kind, seed)
            require(seed in seeds, context)
            val = float(row["accuracy" if kind in ("train", "brute-force") else "accuracy-bound"])
            require(0 <= val <= 1, context)
            if kind == "train":
                require(seed not in train, context)
                info = weights[str(seed)]
                require(integer(row["model-seed"]) == reseed(seed, "model") == info["model_seed"], context)
                require(integer(row["dataset-seed"]) == reseed(seed, "dataset_seed"), context)
                require(hashlib.sha256(Path(info["file"]).read_bytes()).hexdigest() == info["sha256"], context)
                train[seed] = val
                continue
            if kind == "brute-force":
                key = "Brute"
                hits = integer(row["num_correct"])
                samples = hits + integer(row["num_incorrect"])
                sample_counts.add(samples)
                if k == 4:
                    require(samples == n and abs(hits/n - val) < 1e-15, context)
                else:
                    require(0 < samples < n, context)  # raw counts are NOT importance weighted
            else:
                accuracy = values[seed]["Brute"]
                require(abs(val/accuracy - float(row["normalized-accuracy-bound"])) < 1e-14, context)
                if k == 4:
                    require(val <= accuracy, context)
                if kind == "cubic":
                    key = "Cubic"
                    count = integer(row["correct-count-lower-bound"])
                    require(abs(count/n - val) < 1e-15, context)
                else:
                    key = row["tricks"]
                    require(integer(row["total-sequences"]) == n, context)
                    frac = integer(row["dropped-sequences"])/n
                    require(abs(frac - float(row["dropped-sequences-frac"])) < 1e-14, context)
            require(key not in values[seed], (context, key, "duplicate"))
            values[seed][key] = val
    expected = set().union(*groups.values())
    require(len(expected) == 102 and all(set(d) == expected for d in values.values()), (k, v, "grid"))
    require(len(sample_counts) == 1, (k, v, "inconsistent sample counts"))
    print(f"k={k} v={v} n={len(train)} train_mean={statistics.mean(train.values()):.10f} "
          f"train_std={statistics.pstdev(train.values()):.10f} evaluated_per_model={sample_counts.pop()}")
    for seed, data in sorted(values.items()):
        all_best = max(x for key, x in data.items() if key not in {"Brute", "Cubic"})
        sub_best = max(data[key] for key in groups["SubCubic"])
        if all_best != sub_best:
            print("AnySubcubic differs", k, v, seed, all_best, sub_best)
    for (method, labels), entry in zip(groups.items(), PAPER[k, v].split(), strict=True):
        vals = [max(values[s][key] for key in labels) for s in sorted(seeds)]
        mean, std = statistics.mean(vals), statistics.pstdev(vals)
        ref_mean, ref_std = entry.split("/")
        yield dict(k=k, v=v, method=method, n=len(vals), mean=mean, std=std, min=min(vals), max=max(vals),
                   variants=len(labels), r0_mean=ref_mean, r0_std=ref_std, delta_pp=100*(mean-float(ref_mean)),
                   mean_literal_match=in_printed_interval(mean, ref_mean),
                   std_literal_match=in_printed_interval(std, ref_std),
                   metric=("exhaustive" if k == 4 else "importance_sampling") if method == "Brute"
                          else "lower_bound", grade="R1")


def save_or_check(path, content, check):
    if path.exists() or check:
        require(path.read_text(encoding="utf-8") == content, f"mismatch with stored {path}")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="verify existing files without writing")
    args = p.parse_args()
    groups = table_groups()
    seeds = Path("upstream/code/notebooks_jason/max_of_4_seeds.txt").read_text().split()
    require(len(seeds) == len(set(map(int, seeds))) == 151, "seed file")
    rows = [r for k, v in PAPER for r in run_one(k, v, set(map(int, seeds)), groups)]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save_or_check(Path("configs/groups.json"), json.dumps(groups, indent=2) + "\n", args.check)
    save_or_check(Path("results/cache.csv"), out.getvalue(), args.check)
    print("R1 verified 5 x 151 x 102 cached records plus 755 training rows")
    for row in rows:
        if not row["mean_literal_match"] or not row["std_literal_match"]:
            print("strict rounding exception", row)


if __name__ == "__main__":
    main()
