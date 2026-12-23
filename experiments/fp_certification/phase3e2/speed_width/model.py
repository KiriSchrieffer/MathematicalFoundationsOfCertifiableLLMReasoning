"""Deterministic transformations of the already archived scale-v1 K=4 models."""
from hashlib import sha256
import json
from pathlib import Path

from ..scale import engine as sc
from ...phase3c.checker import require,validate
from ..pipeline import wire,signature

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCALE=ROOT/"results"/"scale_v1"
DESIGN="2d96a11c4e71ce9eacf8548ed5505195d1d317cd12b07b7963aa50647f88a56b"
SHAPES=((16,32),(32,32),(48,32),(64,32),(64,128))


def roster():
    raw=(SCALE/"design.json").read_bytes()
    require(sha256(raw).hexdigest()==DESIGN,"scale roster")
    rows=[(i,d) for name,i,d in json.loads(raw)["ordered"] if name=="4-64"]
    require(len(rows)==10 and len(dict(rows))==10,"wrong original subjects")
    return rows


def transformed(w,v,d):
    require((v,d) in SHAPES,"unplanned width/vocabulary")
    if d==32:
        if v==64:
            return w
        return {**w,"E":w["E"][:v],"U":[row[:v] for row in w["U"]]}
    out={}
    for key,matrix in w.items():
        width=v if key=="U" else d
        length=len(matrix) if key in ("E","P") else d
        entries=[[(x*2 if key=="Q" else x) for x in row]+[0]*(width-len(row)) for row in matrix]
        out[key]=entries+[[0]*width for _ in range(length-len(matrix))]
    return out


def loader(task):
    base,origin=sc.weights("4-64",task["seed"])
    require(origin==task["sha256"],"unexpected source weight")
    v,d=task["v"],task["d"]
    w=transformed(base,v,d)
    if v==64 and d==32:
        return w,origin
    # The transformed source is entirely determined by these public fields.
    identity=signature(dict(parent=origin,k=4,v=v,d=d,rule="prefix-truncate-or-zero-pad-Q-times-two-v1"))
    return w,identity


def tasklist():
    jobs=[]
    base=[16,32,48,64]
    for i,(seed,weight) in enumerate(roster()):
        # Rotated blocks, reversed in the second block of four models.
        order=base[i%4:]+base[:i%4]
        if (i//4)%2:
            order.reverse()
        for v in order:
            widths=[32,128] if v==64 else [32]
            if i%2:
                widths.reverse()
            for d in widths:
                measure_oracle_first=bool((i+SHAPES.index((v,d)))%2)
                jobs.append(dict(seed=seed,sha256=weight,v=v,d=d,oracle_first=measure_oracle_first,
                                 label=f"{seed}-{v}-{d}"))
    return jobs
