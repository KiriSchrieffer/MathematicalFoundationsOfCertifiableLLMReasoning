"""Independent CPU reconstruction of Gross et al. v14 B.1 and MAX_OF_4_CONFIG.

Run in experiments/gross_reproduction with python -m scripts.train [--limit 1].
Weights and deterministic samples are generated locally. No checkpoint is loaded.
"""
import argparse
import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from scripts.extract import reseed

SEEDS = [123, 124, 125]
STEPS, BATCH, VOCAB, DIM, LENGTH = 3000, 128, 64, 32, 4
HYPER = dict(lr=0.001, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01)
ARCH = dict(n_layers=1, n_heads=1, d_head=DIM, d_model=DIM, n_ctx=LENGTH,
            d_vocab=VOCAB, d_vocab_out=VOCAB, act_fn=None, d_mlp=None, attn_only=True,
            normalization_type=None, use_attn_scale=True,
            positional_embedding_type="standard", attention_dir="causal")
SHAPES = dict(E=(VOCAB, DIM), P=(LENGTH, DIM), **dict.fromkeys("QOKV", (DIM, DIM)), U=(DIM, VOCAB))
STD = 0.8 / math.sqrt(DIM)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rng(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def initialize(model_seed):
    # TransformerLens v2.9.1 HookedTransformer._init_weights_gpt2, registration
    # order: AbstractAttention registers Q,O before Attention registers K,V.
    gen = rng(model_seed)
    return {k: torch.nn.Parameter(torch.empty(shape, dtype=torch.float32, device="cpu")
                                 .normal_(mean=0., std=STD, generator=gen))
            for k, shape in SHAPES.items()}


def draw(seed, n):
    # MaxOfNIterableDataset with pick_max_first=False, no EOS. Compare the
    # vectorized stream against one randint per example on this torch build.
    data = torch.randint(0, VOCAB, (n, LENGTH), generator=rng(seed))
    gen = rng(seed)
    check = torch.stack([torch.randint(0, VOCAB, (LENGTH,), generator=gen)
                         for _ in range(min(n, 2 * BATCH))])
    if not torch.equal(data[:len(check)], check):
        raise RuntimeError("batched RNG diverged from per-example stream")
    return data


def logits(w, x):
    # The last row has no masked keys. Earlier query rows cannot feed back
    # into the last row in the single layer, so they are omitted.
    r = w["E"][x] + w["P"]
    q = r[:, -1:] @ w["Q"]
    k = r @ w["K"]
    a = torch.softmax((q @ k.transpose(1, 2)) / math.sqrt(DIM), dim=-1)
    return (r[:, -1] + (a @ (r @ w["V"]))[:, 0] @ w["O"]) @ w["U"]


def loss_fn(out, target):
    # Finite-input branch of gbmi.utils.log_softmax. Exclude exactly one
    # argmax term before log1p even when several logits share the maximum.
    j = out.argmax(-1, keepdim=True)
    centered = out - out.gather(-1, j)
    residual = centered.exp().scatter(-1, j, 0.0).sum(-1, keepdim=True)
    return -(centered - torch.log1p(residual)).gather(-1, target[:, None]).mean()


@torch.no_grad()
def evaluate(w, x):
    hits, loss = 0, 0.
    for batch in x.split(BATCH):
        y = batch.amax(1)
        out = logits(w, batch)
        hits += int((out.argmax(1) == y).sum())
        loss += float(loss_fn(out, y)) * len(batch)
    return dict(total=len(x), correct=hits, accuracy=hits/len(x), loss=loss/len(x))


def train_one(seed):
    model_seed = reseed(seed, "model")
    dataset_seed = reseed(seed, "dataset_seed")
    train_seed, test_seed = (reseed(dataset_seed, tag) for tag in ("train", "test"))
    start, cpu = time.perf_counter(), time.process_time()
    w = initialize(model_seed)
    init_hash = sha(b"".join(a.detach().numpy().tobytes() for a in w.values()))
    train = draw(train_seed, STEPS*BATCH)
    test = draw(test_seed, 1024)
    optimizer = torch.optim.AdamW(w.values(), **HYPER)
    t0, c0 = time.perf_counter(), time.process_time()
    log = ["step,pre_update_loss,pre_update_correct,total"]
    for step, x in enumerate(train.split(BATCH), 1):
        y = x.amax(1)
        optimizer.zero_grad(set_to_none=True)
        out = logits(w, x)
        loss = loss_fn(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at seed {seed}, step {step}")
        loss.backward()
        optimizer.step()
        hits = int((out.detach().argmax(1) == y).sum())
        log.append(f"{step},{loss.item():.10g},{hits},{len(x)}")
        if step == 1 or step % 500 == 0:
            print("seed", seed, "step,loss,correct,total", log[-1], flush=True)
    t1, c1 = time.perf_counter(), time.process_time()
    train_metrics = evaluate(w, train)
    test_metrics = evaluate(w, test)
    t2, c2 = time.perf_counter(), time.process_time()
    info = dict(seed=seed, model_seed=model_seed, dataset_seed=dataset_seed,
                train_seed=train_seed, test_seed=test_seed, init_sha256=init_hash,
                train_tensor_sha256=sha(train.numpy().tobytes()),
                test_tensor_sha256=sha(test.numpy().tobytes()),
                train=train_metrics, test=test_metrics,
                setup_wall_s=t0-start, setup_cpu_s=c0-cpu,
                wall_s=t1-t0, cpu_s=c1-c0, evaluation_wall_s=t2-t1, evaluation_cpu_s=c2-c1,
                peak_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None))
    buf = io.BytesIO()
    np.savez(buf, **{k: a.detach().numpy() for k, a in w.items()})
    return info, buf.getvalue(), ("\n".join(log)+"\n").encode("ascii")


def put(path, blob, *, update=False):
    if path.is_file() and not update:
        if path.read_bytes() != blob:
            raise ValueError(f"{path} conflicts with regenerated output")
        return
    pending = path.with_suffix(path.suffix+".partial")
    pending.write_bytes(blob)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, len(SEEDS)+1), default=len(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    base = Path("models/train-4-64.json")
    source_hash = sha(Path(__file__).read_bytes())
    cfg = dict(commit=json.loads(Path("upstream/tree.json").read_bytes())["sha"],
               config=ARCH, source_sha256=source_hash,
               training=dict(implementation="independent PyTorch last-query only",
                             torch=str(torch.__version__), numpy=np.__version__, threads=1,
                             seed_function_sha256=sha(Path("scripts/extract.py").read_bytes()),
                             seeds=SEEDS, dtype="float32", device="cpu", deterministic=True,
                             biases="zero, frozen", init="gpt2", init_std=STD,
                             parameter_order=list(SHAPES), optimizer="AdamW", **HYPER,
                             steps=STEPS, batch_size=BATCH, samples=STEPS*BATCH,
                             loss="mean negative log probability using log1p",
                             sampling="uniform with replacement", test_samples=1024))
    records = {}
    if base.exists():
        saved = json.loads(base.read_bytes())
        records = saved.pop("models")
        if saved != cfg:
            raise ValueError("training config, software or source hash changed")
        for key, row in records.items():
            if int(key) != row["seed"] or row["model_seed"] != reseed(int(key), "model"):
                raise ValueError(f"seed mismatch for {key}")
            for field, digest in [("file", "sha256"), ("log", "log_sha256")]:
                if sha(Path(row[field]).read_bytes()) != row[digest]:
                    raise ValueError(f"digest mismatch for {row[field]}")
    for seed in SEEDS[:args.limit]:
        if str(seed) in records:
            print("verified and reused", seed, flush=True)
            continue
        info, weights, history = train_one(seed)
        file = Path(f"models/train-4-64-{seed}.npz")
        log = Path(f"logs/train-4-64-{seed}.csv")
        put(file, weights)
        put(log, history)
        info.update(file=file.as_posix(), sha256=sha(weights), log=log.as_posix(), log_sha256=sha(history))
        records[str(seed)] = info
        encoded = json.dumps(dict(cfg, models=records), indent=2, allow_nan=False).encode()
        put(base, encoded, update=True)
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
