"""Drivers on raw weights only. The post-hoc F0 check lives outside this module."""
import gc
import gzip
import json
import os
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from contextlib import contextmanager

import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import validate, require
from ..phase3d2 import experiment, rebuild, fresh, half
from ..phase3d2.experiment import wire
from . import accelerated as acc, cover
from .verification.cover import verify
from .scripts.restore import ROOT

D=64**4
GRAPH="K4V64d32-RNE-gradual-nonfused-exponentialCR-ordered-max-strict"
MAX_SIZE=192*1024**2


def signature(a):
    return sha256(wire(a)).hexdigest()


def write(path,raw):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    stage=path.with_name(path.name+".part")
    with stage.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    stage.rename(path)


def load_packet(path):
    with gzip.open(path,"rb") as f:
        raw=f.read(MAX_SIZE+1)
        require(len(raw)<=MAX_SIZE,"payload too large")
    data=json.loads(raw)
    require(wire(data)==raw,"require unique canonical JSON")
    return data


def stage(w,lib=None):
    t=perf_counter()
    fp.exp_neg.cache_clear()
    require(validate(w)==(4,64,32),"only 4-64-32")
    identity=signature(w)
    if lib is None:
        roots,c,stats=rebuild.fresh(w)
        start,edge,gate,bound=fresh.bundle(roots,c,w)
        rev=None
    else:
        roots,ev,stats=acc.bulk(w,lib)
        start,edge,gate,rev=acc.local_cells(roots,ev)
        bound=None
    require(sum(cover.volume(c[1]) for c in start)==stats["remaining"],"wrong residual mass")
    header=dict(graph=GRAPH,weights=identity,mask=stats["mask_sha256"],
                root=signature(roots),initial=stats["initial_sha256"],
                accepted=stats["certified"],remaining=stats["remaining"],cells=len(start))
    stats["stage_time"]=perf_counter()-t
    return (header,start,edge,gate,rev,bound,stats)


def signal_packet(w,state):
    h,start,edge,gate,rev,bound,stats=state
    if bound is None:
        bound=half.Bound(w)
    data,details=experiment.evaluate(start,edge,gate,bound,"signal")
    history=fresh.count(data["records"],h["accepted"])
    return dict(header=h,rule="frozen-signal-H",ledger=data),dict(
        history=history,claimed=history[-1][-1],half_calls=sum(r["half_calls"] for r in details))


def new_packet(w,state,mode="adaptive"):
    h,start,edge,gate,rev,bound,stats=state
    search=cover.Search(w,edge,mode=mode)
    claims=search.solve(start,rev)
    return dict(header=h,rule="frontier-dual-"+mode,claims=claims),dict(search.stats)


def replay(w,state,packet,rule):
    h,start,edge,gate,rev,bound,stats=state
    require(type(packet) is dict and packet.get("rule")==rule and
            wire(packet.get("header"))==wire(h),"model, graph or baseline mismatch")
    if rule=="frozen-signal-H":
        fresh_packet,details=signal_packet(w,state)
        require(wire(fresh_packet)==wire(packet),"signal recomputation mismatch")
        return details
    require(rule=="frontier-dual-adaptive" and set(packet)=={"header","rule","claims"},"new rule")
    rec=verify(w,start,edge,rev,packet["claims"])
    require(rec["inputs"]==h["remaining"],"unexpected residual domain")
    rec["claimed"]=h["accepted"]+rec["proved"]
    rec["ceiling"]=D-rec["refuted"]
    require(rec["claimed"]<=rec["ceiling"],"bad interval")
    return rec


def cold(loader,out,method,save_extra=False):
    """Each timed cold job pays two table builds AND two compilations.

    loader returns (weights, byte digest). Validation of weights and serialization
    are inside the measurement. Hardware truth and archive analysis are outside.
    """
    require(method in ("reference","optimized","frontier"),"mode")
    out=Path(out)
    start=perf_counter()
    w,source=loader()
    first=perf_counter()
    if method=="reference":
        state=stage(w)
        compile_s=0.0 # reported separately by legacy common
    else:
        with acc.build() as lib:
            state=stage(w,lib)
            compile_s=lib.build_info["seconds"]
    ready=perf_counter()
    gen=state[-1]
    packet,produced=(new_packet(w,state) if method=="frontier" else signal_packet(w,state))
    rule=packet["rule"]
    searched=perf_counter()
    raw=wire(packet)
    key=sha256(raw).hexdigest()
    blob=gzip.compress(raw,compresslevel=3,mtime=0)
    write(out,blob)
    size=len(blob)
    raw_size=len(raw)
    wrote=perf_counter()
    del packet,raw,blob,state,w
    gc.collect()
    w,again=loader()
    require(source==again,"model bytes changed")
    packet=load_packet(out)
    require(signature(packet)==key,"artifact changed")
    read=perf_counter()
    if method=="reference":
        state=stage(w)
        verify_compile_s=0.0
    else:
        with acc.build() as lib:
            state=stage(w,lib)
            verify_compile_s=lib.build_info["seconds"]
    built=perf_counter()
    checked=replay(w,state,packet,rule)
    require(checked["claimed"]<=D,"invalid tally")
    wall=perf_counter()
    summary=dict(name=method,source=source,header=packet["header"],raw_sha256=key,
               bytes=size,uncompressed=raw_size,producer=produced,verified=checked,
               generation=gen,reconstruction=state[-1],times=dict(
               load=first-start,setup=ready-first,search=searched-ready,save=wrote-searched,
               reset_reload=read-wrote,rebuild=built-read,verify=wall-built,
               candidate=wrote-start,checking=wall-wrote,total=wall-start,
               compile_included=compile_s+verify_compile_s+gen.get("compile_s",0.)+state[-1].get("compile_s",0.)))
    if save_extra:
        return summary,state,packet
    return summary
