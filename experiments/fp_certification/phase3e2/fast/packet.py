"""Cold-weight two-sided proof with independent complement verification."""
import gc
import gzip
import json
import struct
import io
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np

from ..pipeline import wire,write,require,signature
from . import engine as f
from .box import ExactBox,axes,bits

GRAPH="binary32-RN-even-gradual-ordered-dot-no-fma-crsqrt-crexp-last-query-strict"
RULE="S1-T44-first-max-slices-complement-exception-ordered-interval-v1"
MAX_BYTES=512*1024**2


def meta(model,source):
    t=model.t
    return dict(graph=GRAPH,rule=RULE+("-column" if model.lib.columns else ""),
                weights=signature(model.w),archive=source,
                k=t.k,v=t.v,d=t.d,domain=t.v**t.k)


def encode(header,records):
    data=wire(header)
    blob=bytearray(struct.pack("<I",len(data))+data)
    for matrix,claims in records:
        blob.extend(struct.pack("<II",len(matrix),len(claims)))
        blob.extend(matrix.tobytes())
        blob.extend(claims.tobytes())
    require(len(records)==header["v"] and len(blob)<=MAX_BYTES,"serialized length")
    return bytes(blob)


def decode(raw,expected):
    require(4<=len(raw)<=MAX_BYTES,"payload size")
    L,=struct.unpack_from("<I",raw)
    tag=wire(expected)
    require(L<=4096 and L==len(tag) and raw[4:4+L]==tag,"untrusted graph, source or metadata")
    p=4+L
    records=[]
    for _ in range(expected["v"]):
        require(p+8<=len(raw),"missing query")
        n,x=struct.unpack_from("<II",raw,p)
        p+=8
        require(x<=n<=min(10_000_000,expected["v"]**(expected["k"]-1)) and
                p+32*n+2*x<=len(raw),"query length")
        # Copy after parsing to ensure native pointer alignment.
        matrix=np.frombuffer(raw,dtype="<u8",count=4*n,offset=p).copy().reshape(-1,4)
        p+=32*n
        claims=np.frombuffer(raw,dtype="<i2",count=x,offset=p).copy()
        p+=2*x
        records.append((matrix,claims))
    require(p==len(raw),"trailing payload")
    return records


def read_file(path,expected):
    with gzip.open(path,"rb") as file:raw=file.read(MAX_BYTES+1)
    return decode(raw,expected),sha256(raw).hexdigest()


def summarize_boxes(rows,labels):
    stat=Counter()
    for row,x in zip(rows,labels,strict=True):
        pop=int(row[1]).bit_count()*int(row[2]).bit_count()
        tag="win" if x==0 else "lose" if x<0 else "tie"
        stat[tag+"_inputs"]+=pop
        stat[tag+"_groups"]+=1
        stat[tag+"_singletons"]+=int(pop==1)
    return stat


def producer(model):
    start=perf_counter()
    t=model.t
    box=ExactBox(model)
    result=[]
    counts=np.zeros(11,np.int64)
    stage=Counter()
    terminal=Counter()
    for q in range(t.v):
        a=perf_counter()
        z=f.sc.enclosure(model.lib,t,q)
        b=perf_counter()
        rows,stats=f.propose_one(model,q,z)
        c=perf_counter()
        counts+=stats
        band=np.flatnonzero(rows[:,3])
        labels=[]
        if len(band):
            blocks=[]
            j=0
            for position in band.tolist():
                if position>j:blocks.append(rows[j:position])
                entries=[]
                for row,value in box.separate(q,rows[position].tolist()):
                    entries.append(row)
                    labels.append(value)
                blocks.append(np.asarray(entries,np.uint64))
                j=position+1
            if j<len(rows):blocks.append(rows[j:])
            rows=np.ascontiguousarray(np.vstack(blocks))
            terminal.update(summarize_boxes(rows[rows[:,3]>0],labels))
        result.append((rows,np.array(labels,np.int16)))
        stage.update(enclosure=b-a,search=c-b,box=perf_counter()-c)
    fields=["inputs","reverse","band","reverse_groups","band_groups","slices","whole_pass",
            "whole_reverse","active_total","all_rival_inputs","all_rival_classes"]
    report=dict(zip(fields,counts.tolist(),strict=True))
    report.update(terminal)
    report.update(box.counters)
    report["proved"]=report["inputs"]-report["reverse"]-report["band"]+terminal["win_inputs"]
    report["refuted"]=report["reverse"]+terminal["lose_inputs"]
    report["ties"]=terminal["tie_inputs"]
    require(report["inputs"]==t.v**t.k==report["proved"]+report["refuted"]+report["ties"],
            "proposer tally")
    report["seconds"]=dict(stage,total=perf_counter()-start)
    report["exp_cache"]=box.exp.cache_info()._asdict()
    return result,report


def replay(model,records):
    a=perf_counter()
    t=model.t
    box=ExactBox(model)
    stage=Counter()
    counts=np.zeros(4,np.int64)
    terms=Counter()
    require(len(records)==t.v,"missing domains")
    for q,(rows,labels) in enumerate(records):
        t0=perf_counter()
        z=f.sc.enclosure(model.lib,t,q)
        t1=perf_counter()
        status=f.replay_one(model,q,z,rows)
        counts+=status
        t2=perf_counter()
        require(labels.ndim==1 and labels.dtype==np.int16 and status[3]==len(labels),"term count")
        pos=0
        for i in range(0,len(rows),4096):
            block=rows[i:i+4096]
            pending=block[block[:,3]>0].tolist()
            values=[]
            for row in pending:
                res=box.decide(q,row,checking=True)
                require(res is not None,"undecided proof")
                values.append(res)
            require(values==labels[pos:pos+len(values)].tolist(),"incorrect terminal label")
            pos+=len(values)
            terms.update(summarize_boxes(pending,values))
        require(pos==len(labels),"missing terminal")
        stage.update(enclosure=t1-t0,rectangles=t2-t1,box=perf_counter()-t2)
    total,negative,band,regions=counts.tolist()
    accept=total-negative-band+terms["win_inputs"]
    reject=negative+terms["lose_inputs"]
    ties=terms["tie_inputs"]
    require(total==t.v**t.k==accept+reject+ties,"incomplete census")
    return dict(inputs=total,reverse=negative,band=band,terminal_groups=regions,
                proved=accept,refuted=reject,ties=ties,terminal=dict(terms),calls=dict(box.counters),
                seconds=dict(stage,total=perf_counter()-a))


def cycle(lib,loader,path,extra=False,compare=False,extract=None):
    """Two fresh front ends, projection tables, proof serialization, and recheck.

    Source compilation is reported separately. No model-dependent caching
    across trials. The optional extraction callback also runs on the clock.
    """
    start=perf_counter()
    f.fp.exp_neg.cache_clear()
    w,source=loader()
    model=f.prepare(lib,w,compare=compare)
    header=meta(model,source)
    info=model.info
    setup=perf_counter()
    first,stats=producer(model)
    gen=perf_counter()
    raw=encode(header,first)
    blob=gzip.compress(raw,compresslevel=2,mtime=0)
    write(path,blob)
    key=sha256(raw).hexdigest()
    nbytes,nraw=len(blob),len(raw)
    saved=perf_counter()
    del first,model,w,raw,blob
    gc.collect()
    f.fp.exp_neg.cache_clear()
    w,source=loader()
    second=f.prepare(lib,w,compare=False)
    expected=meta(second,source)
    rebuilt=perf_counter()
    proof,key2=read_file(path,expected)
    require(key==key2,"file changed")
    loaded=perf_counter()
    checked=replay(second,proof)
    require(all(checked[n]==stats[n] for n in ("inputs","reverse","band","proved","refuted","ties")),
            "counts disagree")
    verified=perf_counter()
    result=extract(second,proof,checked) if extract is not None else None
    end=perf_counter()
    report=dict(header=header,identity=key,model=[info,second.info],produced=stats,verified=checked,
                bytes=nbytes,uncompressed=nraw,seconds=dict(load_prepare=setup-start,
                 search_generate=gen-setup,archive=saved-gen,clear_rebuild=rebuilt-saved,
                 reload=loaded-rebuilt,replay=verified-loaded,materialize=end-verified,
                 candidate=saved-start,checking=verified-saved,without_ids=verified-start,total=end-start,
                 build_separate=lib.meta["compile"]))
    if extra:return report,second,proof,result
    return report

def materialize(model,records,checked):
    """Materialize exactly the non-strict IDs, only after the proof is verified."""
    count=checked["refuted"]+checked["ties"]
    require(0<=count<=32*1024**2,"optional ID output exceeds 128 MiB")
    result=np.empty(count,np.uint32)
    pos=0
    for q,(rows,labels) in enumerate(records):
        code=model.lib.materialize(model.t.k,model.t.v,q,rows,len(rows),labels,len(labels),result[pos:],len(result)-pos)
        require(0<=code<=len(result)-pos,"wrong ID extraction")
        pos+=code
    result.sort()
    require(pos==count and (not count or (result[-1]<checked["inputs"] and
            np.all(result[:-1]<result[1:]))),"invalid complement IDs")
    return result
