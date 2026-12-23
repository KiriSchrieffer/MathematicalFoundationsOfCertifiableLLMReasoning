"""Differential stage-by-stage audit on the four Phase 3A boundary witnesses."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from experiments.fp_certification import preflight
from . import arithmetic
from .certificate import canonical
from .checker import load_official, require

HERE = Path(__file__).resolve().parent


def trace(op, w, x):
    # One graph description, two separate scalar implementations. Check that
    # each instrumented run also agrees with its standalone forward program.
    r = [op.add(w["E"][t], pos) for t, pos in zip(x, w["P"], strict=True)]
    q = op.linear(r[-1], w["Q"])
    k = [op.linear(row, w["K"]) for row in r]
    v = [op.linear(row, w["V"]) for row in r]
    scale = op.sqrt_int(len(q))
    raw = [op.dot(q, key) for key in k]
    s = [op.rn(a*op.ONE, scale) for a in raw]
    shifted = [op.rn(a-max(s)) for a in s]
    h = [op.exp_negative(t) if op is preflight else op.exp_neg(t) for t in shifted]
    prefixes = []
    d = 0
    for t in h:
        d = op.rn(d+t)
        prefixes.append(d)
    p = [op.rn(t*op.ONE, d) for t in h]
    z = op.linear(p, v)
    o = op.linear(z, w["O"])
    y = op.add(o, r[-1])
    out = op.linear(y, w["U"])
    require(out == op.forward(w, x), "instrumentation mismatch")
    return dict(rows=r, query=q, keys=k, values=v, sqrt_d=scale, query_key=raw, scores=s,
                shifted=shifted, exponential=h, sums=prefixes, probabilities=p, attention=z,
                output_projection=o, residual=y, logits=out)


def run():
    probes = json.loads((HERE.parent/"preflight.json").read_text("utf8"))["reference_probes"]
    require([rec["seed"] for rec in probes] == [17194,1951,11130,15662], "boundary selection")
    result = []
    for rec in probes:
        seed, x = rec["seed"], rec["tokens"]
        w = load_official(seed)
        old = preflight.read_weights(seed, preflight.read_base(seed))
        require(old == w, "input bit decoding differs")
        left = trace(preflight, old, x)
        right = trace(arithmetic, w, x)
        require(left == right, "intermediate values differ")
        logits = right["logits"]
        m = max(x)
        competitor = max(t for j, t in enumerate(logits) if j != m)
        margin = Fraction(logits[m]-competitor, arithmetic.ONE)
        predicted = logits.index(max(logits))
        require(predicted == rec["predicted"] and str(margin) == rec["margin_exact"], "boundary mismatch")
        result.append(dict(seed=seed, x=x, target=m, predicted=predicted, margin=str(margin),
                           real_margin_interval_in_1e_minus_12=rec["real_margin_interval_in_1e_minus_12"],
                           stage_sha256={k:sha256(canonical(v)).hexdigest() for k,v in right.items()}))
    return dict(status="matched", unit_exponent=-149, probes=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    path = parser.parse_args().output
    payload = json.dumps(run(), indent=2)+"\n"
    if path:
        with path.open("x", encoding="utf8", newline="\n") as file:
            file.write(payload)
    print(payload, end="")
