"""Frozen weight-only estimates. No filesystem access except local versioned parameters."""
from hashlib import sha256
from pathlib import Path
import json
import math
from .features import features


HERE=Path(__file__).resolve().parent
D=64**4
VERSION="P7-directional-1"
TARGETS=("split","H","frontier","headroom")
PREDICTORS={
    "split":["proxy_primary_opportunity"],
    "H":["numeric_gap","proxy_row_last_narrow"],
    "frontier":["residual_gap"],
    "headroom":["residual_gap"],
}
COMPARATORS={
    "constant":[],
    "accuracy":["failed"],
    "margin":["low"],
    "prior":["residual"],
    "joint":["failed","low","residual"],
}


def engineered(f):
    # A common numerical scale is selected from historical sensitivity analysis.
    return {**f,"numeric_gap":max(0,f["proxy_row_narrow"]-f["proxy_row_micro"]),
            "residual_gap":f["proxy_primary_signal"]+f["proxy_row_micro"]}


def digest(obj):
    raw=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    return sha256(raw).hexdigest()


def parameters():
    packet=json.loads((HERE/"params.json").read_bytes())
    if (packet["version"]!=VERSION or packet["size"]!=183 or
            packet["predictors"]!=PREDICTORS or packet["comparators"]!=COMPARATORS):
        raise ValueError("unexpected parameter version")
    return packet


def score(x,params):
    total=params["intercept"]
    for name,coef in params["coefficients"].items():
        v=x[name]
        total+=math.copysign(math.log1p(abs(v)),v)*coef
    if not math.isfinite(total):
        raise ArithmeticError("nonfinite prediction")
    return min(D,max(0.,math.expm1(min(total,math.log1p(D)))))


def predict(w):
    """Fixed grid weights in -> JSON-native, nonintegral count estimates out."""
    f=engineered(features(w))
    params=parameters()
    estimates={t:score(f,params["fit"][t]["structural"]) for t in TARGETS}
    support={k:f[k] for k in ("proxy_primary_opportunity","proxy_primary_middle",
             "proxy_primary_signal","proxy_row_narrow","proxy_row_last_narrow",
             "proxy_row_micro","numeric_gap","residual_gap")}
    return dict(version=VERSION,weights=digest(w),parameters=digest(params),
                estimates=estimates,support=support)


def evaluate(records):
    """After forecast sealing only. Required outcomes and usage in PROTOCOL.md."""
    from .statistics import evaluate_records
    return evaluate_records(list(records),parameters())
