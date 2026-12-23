"""Replay the full numerical comparison before seeing any ground truth."""
from collections import Counter
from itertools import product
from hashlib import sha256
from time import perf_counter
from math import prod
from fractions import Fraction
from . import enhance as x, cells,polar,transfer
from .review import product as precise,product_check
from ..trial.config import gzput,gzread,digest,require,wire,signature
from ...phase3c import arithmetic as fp
import numpy as np


def strip(record):
    if type(record) is dict:
        return {k:strip(v) for k,v in record.items() if k not in ("seconds","prepare_s","all_s")}
    if type(record) in (list,tuple):return [strip(v) for v in record]
    return record


def replay(lib,w,folder):
    begin=perf_counter()
    proposal=x.generate(lib,w)
    generated=perf_counter()
    dest=folder/"groups.json.gz"
    gzput(dest,proposal)
    del proposal
    restored=gzread(dest)
    read=perf_counter()
    recomputed=x.generate(lib,w)
    require(wire(strip(recomputed))==wire(strip(restored)),"arithmetic replay changed")
    require(restored["source"]==signature(w),"wrong weight identity")
    replayed=perf_counter()
    return restored,dict(generation=generated-begin,write_read=read-generated,replay=replayed-read,
          bytes=dest.stat().st_size,receipt=digest(dest),semantic=signature(strip(restored)))


def group(w,sets):
    b=x.half.Bound(w)
    gen=x.numeric.Numeric(w,bound=b)
    mixed=x.controls._proxy(b)
    records=[]
    for axes in sets:
        if prod(map(len,axes))<2:continue
        m=max(map(max,axes))
        rivals=[a for a in range(len(w["E"])) if a!=m]
        records.append(x.compare(w,b,gen,mixed,axes,rivals))
    count=sum(r["mass"] for r in records)
    return dict(source=signature(w),groups=records,statistics=dict(multiple=count))


def partitions(k,v):
    for q in range(v):
        for m in range(q,v):
            if q==m:
                yield [list(range(m+1)) for _ in range(k-1)]+[[q]]
            else:
                for pos in range(k-1):
                    yield [list(range(m)) if t<pos else [m] if t==pos else list(range(m+1)) for t in range(k-1)]+[[q]]


def smoke():
    from ...phase3c.small import synthetic
    result=[]
    for cfg in ((3,3,32,2),(3,4,32,3),(3,5,32,4),(2,4,32,7)):
        w,_=synthetic(*cfg)
        w["Q"]=[[0]*32 for _ in range(32)]
        for name in ("V","O","U"):w[name]=[[x0>>2 for x0 in row] for row in w[name]]
        if cfg[-1]==7:w["U"]=[[row[0]]*cfg[0] for row in w["U"]]
        sets=list(partitions(cfg[1],cfg[0]))
        seen=[a for A in sets for a in product(*A)]
        require(len(set(seen))==len(seen)==cfg[0]**cfg[1],"tiny decomposition")
        rec=group(w,sets)
        info=x.audit(w,rec)
        pos=neg=ties=0
        for t in seen:
            y=fp.forward(w,t)
            margin=y[max(t)]-max(val for j,val in enumerate(y) if j!=max(t))
            pos+=margin>0;neg+=margin<0;ties+=margin==0
        result.append(dict(config=cfg,positive=pos,negative=neg,ties=ties,checks=info["counts"],
                           exact=signature(strip(rec))))
        print(cfg,pos,neg,ties,len(rec["groups"]),flush=True)
    return result


if __name__=="__main__":
    from pathlib import Path
    from ..trial.config import read,put
    import argparse
    import psutil
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    psutil.Process().cpu_affinity([18])
    results=smoke()
    path=Path(__file__).with_name("small.json")
    if p.parse_args().save:put(path,results)
    else:require(wire(read(path))==wire(results),"changed tiny results")
