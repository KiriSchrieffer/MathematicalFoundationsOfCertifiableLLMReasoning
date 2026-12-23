"""Frozen prospective control for pre-F4 forecasts on a (4,64,32) model.

Public API: run(w, lib, folder), then run(w, lib, folder, replay=True).
Only weights, the approved native library and an output directory are used.
This module never consumes reference labels or a list of failed domains.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import os
import numpy as np

from ...phase3c import arithmetic,checker
from ...phase3d import coeff,engine,tables
from ...phase3d2 import experiment,rebuild
from .. import accelerated
from . import legacy_gate,gain_gate

ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"results"/"pre_f4.lock.json"
SCHEME="pre-f4-v1-legacy-in-out-full-refine"
NAMES=("both","neither","joint_only","unresolved")
require=checker.require
wire=experiment.wire


def digest(raw):
    return sha256(raw).hexdigest()


def design():
    source=(Path(__file__),*(Path(m.__file__) for m in (
        gain_gate,legacy_gate,arithmetic,checker,coeff,engine,tables,experiment,rebuild,accelerated)),
        Path(accelerated.__file__).with_name("native.cpp"),engine.HERE/"compare.cpp",
        Path(rebuild.__file__).with_name("windows.cpp"))
    prefix=ROOT.parents[1]
    return dict(scheme=SCHEME,graph=checker.GRAPH,methods=[3,4],order=["in","out","full","refine"],
        cubic_sha256=digest(Path(rebuild.cubic.__file__).read_bytes()),
        forecast_order=list(NAMES),projection44=gain_gate.ERROR44,threshold44=gain_gate.GATE44,
        shape=[4,64,32],sources={p.relative_to(prefix).as_posix():digest(p.read_bytes()) for p in source})


def lock_digest():
    raw=LOCK.read_bytes()
    require(json.loads(raw)==design(),"pre-F4 lock changed")
    return digest(raw)


def _commit(folder,name,record,replay,resume):
    path=folder/name
    raw=wire(record)
    if replay or (resume and path.exists()):
        require(gzip.decompress(path.read_bytes())==raw,"pre-F4 replay mismatch")
    else:
        with path.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
            f.flush()
            os.fsync(f.fileno())
        require(gzip.decompress(path.read_bytes())==raw,"pre-F4 write verification")
    return digest(raw)


def _section(names,start,matrix,ev):
    stop=start+len(names)
    values=matrix[start:stop,2:].copy()
    values[np.arange(len(names)),ev.groups[start:stop,1]]=np.iinfo(np.int64).max
    minimum=values.min(axis=1)
    passes=minimum>=gain_gate.GATE44
    return dict(groups=len(names),inputs=int(ev.expected[start:stop].sum()),
        group_sha256=digest(wire(names)),matrix_sha256=digest(matrix[start:stop].tobytes()),
        passing_groups=int(passes.sum()),passing_inputs=int(ev.expected[start:stop][passes].sum()),
        verdict_bits_little=np.packbits(passes,bitorder="little").tobytes().hex(),
        minimum44=minimum.tolist())


def run(w,lib,folder,*,replay=False,resume=False):
    """Paired, deterministic prospective control. Only initial run writes files.

    Reuse a single freshly built accelerated.build() handle per worker.
    folder must be per-model. Parameter resume=True accepts already committed,
    identical records and appends missing records only. A changed digest fails.
    """
    folder=Path(folder)
    if not replay:
        folder.mkdir(parents=True,exist_ok=True)
    lock=lock_digest()
    require(checker.validate(w)==(4,64,32),"pre-F4 model shape")
    require(lib.build_info["source"]==design()["sources"]["phase3e2/native.cpp"],"wrong native source")
    arithmetic.exp_neg.cache_clear()
    report,state=legacy_gate.forecast(w,lib)
    ev,sections,F3,pred=state
    report.pop("times")
    require(digest(wire(list(pred)))==report["pre_F4_digest"],"prediction commitment")
    grouped={}
    start=0
    for label,rows in sections.items():
        part="in" if label=="inside" else label
        spec=_section(rows,start,F3,ev)
        spec["predictions"]="".join(str(NAMES.index(p)) for p in pred[start:start+len(rows)])
        grouped[part]=spec
        start+=len(rows)
    require(start==len(pred) and list(grouped)==design()["order"],"legacy ordering")
    header=dict(lock_sha256=lock,scheme=SCHEME,weight_sha256=report["weight"])
    before=dict(header=header,screen=report,parts=grouped)
    early=_commit(folder,"pre_f4.json.gz",before,replay,resume)
    # No projected F4 solve is run in this process for this call before the
    # previous block's durable, re-read commit (or its exact replay).
    F4=engine.measure(lib,ev.tables,(ev.groups,ev.expected),4)
    post={}
    start=0
    total=Counter()
    for label,rows in sections.items():
        part="in" if label=="inside" else label
        spec=_section(rows,start,F4,ev)
        require(spec["group_sha256"]==grouped[part]["group_sha256"],"group drift")
        counts=Counter()
        hits=[]
        for offset,(f3,f4) in enumerate(zip(grouped[part]["minimum44"],spec["minimum44"],strict=True)):
            index=start+offset
            require(f3<=f4,"lost F3 dominance")
            actual="both" if f3>=16 else ("joint_only" if f4>=16 else "neither")
            forecasted=pred[index]
            counts["total"]+=1
            counts["predicted_"+forecasted]+=1
            counts["actual_"+actual]+=1
            counts["contradictions"]+=int(forecasted!="unresolved" and actual!=forecasted)
            if actual=="joint_only":
                hits.append(dict(index=offset,group=rows[offset],inputs=int(ev.expected[index]),
                                 predicted=forecasted,F3=f3,F4=f4))
        spec.update(counts=dict(counts),gains=hits)
        total.update(counts)
        post[part]=spec
        start+=len(rows)
    require(lock_digest()==lock,"sources changed during prospective control")
    after=dict(header=header,pre_f4_sha256=early,parts=post,counts=dict(total))
    late=_commit(folder,"paired_f4.json.gz",after,replay,resume)
    require(total["contradictions"]==0,"pre-F4 contradiction recorded")
    return dict(pre_f4_sha256=early,paired_f4_sha256=late,header=header,counts=dict(total),
        candidates=report["candidate_count"],candidate_points=sum(x["point_value"] for x in report["forecasts"]),
        by_part={k:dict(F3=grouped[k]["passing_inputs"],F4=v["passing_inputs"],
                  group_gain=len(v["gains"]),input_gain=sum(hit["inputs"] for hit in v["gains"]))
                 for k,v in post.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lock",action="store_true")
    args=parser.parse_args()
    if args.lock:
        with LOCK.open("xb") as f:
            f.write(wire(design()))
            f.flush()
            os.fsync(f.fileno())
    print(lock_digest())
