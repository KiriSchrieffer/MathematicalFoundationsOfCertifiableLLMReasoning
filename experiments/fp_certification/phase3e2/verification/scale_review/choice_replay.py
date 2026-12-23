"""Coordinate-sealed audit of CHOICE witnesses, separate from the statistics."""
import os
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
import gzip
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from ...scale import engine,choice,chosen
from ...pipeline import signature,wire,require

HERE=Path(__file__).resolve().parent
OUT=HERE/"choice_results"
ROOT=HERE.parents[1]
CHOICE=ROOT/"results"/"choice_v1"
SCALE=ROOT/"results"/"scale_v1"
CHOICE_SHA="fc43ce3bf67db32dc5cd555481b83b6d703cb124bc27892e9ac92feecd69c003"
SCALE_SHA="2d96a11c4e71ce9eacf8548ed5505195d1d317cd12b07b7963aa50647f88a56b"


def read(path,digest=None):
    raw=path.read_bytes()
    if digest is not None:require(sha256(raw).hexdigest()==digest,"receipt digest "+str(path))
    return raw


def save(path,raw):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():require(path.read_bytes()==raw,"different "+str(path))
    else:
        with path.open("xb") as f:f.write(raw)


def plan():
    doc=json.loads(read(CHOICE/"design.json",CHOICE_SHA))
    require(wire(doc)==wire(chosen.design()),"changed CHOICE plan")
    base=json.loads(read(SCALE/"design.json",SCALE_SHA))
    require(doc["prior"]==SCALE_SHA and doc["ordered"]==base["ordered"],"ordered inputs")
    group=doc["ordered"]
    require(len(group)==len({(a,b) for a,b,_ in group})==50,"CHOICE panel size")
    return group


def receipt(shape,seed,key):
    dest=CHOICE/shape/str(seed)
    stage=json.loads(read(dest/"status.json"))
    require(stage["passed"] and stage["exit"]==0 and not stage["reason"],"CHOICE unfinished")
    audit=json.loads(read(dest/"audit.json",stage["audit"]))
    seal=json.loads(read(dest/"seal.json",audit["seal"]))
    original=json.loads(read(dest/"claimed.json"))
    require(seal["header"]==original["header"] and seal["content"]==original["data"]
            and seal["query"]==original["counts"],"seal/claim mismatch")
    w,src=engine.weights(shape,seed)
    require(src==key and chosen.header(w,key)==seal["header"] and
            signature(w)==seal["header"]["weights"],"model mismatch")
    return w,seal,audit,stage


def messages(shape,seed,seal):
    dest=CHOICE/shape/str(seed)
    k,v,d=seal["header"]["shape"]
    size=k*v*v*7*2
    digest=sha256()
    raw=stored=(dest/"claimed.json").stat().st_size
    for q in range(v):
        p=dest/f"q{q}.gz"
        with gzip.open(p,"rb") as f:
            data=f.read(size+1)
            require(len(data)==size,"payload length")
        digest.update(data)
        raw+=size
        stored+=p.stat().st_size
        yield q,np.frombuffer(data,dtype="<i2").reshape(v,k,v,7)
    require(digest.hexdigest()==seal["content"] and raw==seal["raw_size"]
            and stored==seal["bytes_archive"],"payload integrity")


def repeat(item,lib):
    shape,seed,key=item
    w,seal,audit,stage=receipt(*item)
    t=engine.prepare(lib,w)
    counts=np.zeros(5,dtype=np.int64)
    for q,actual in messages(shape,seed,seal):
        z=engine.enclosure(lib,t,q)
        choice.verify(lib,t,q,z,actual)
        proposed,c=choice.choose(lib,t,q,z)
        require(np.array_equal(proposed,actual),"resubmission differs")
        counts+=c
    require(counts.tolist()==seal["query"],"recomputed counts")
    return dict(shape=shape,seed=seed,content=seal["content"],model=seal["header"]["weights"],
                audit=stage["audit"],dynamic=True,identical_search=True)


def main():
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("--resume",action="store_true",help="Skip locally completed reruns")
    args=p.parse_args()
    timer=perf_counter()
    current=None
    try:
        panel=plan()
        with choice.kernel() as lib:
            for i,item in enumerate(panel):
                current=item
                path=OUT/"replay"/(item[0]+"-"+str(item[1])+".json")
                if not (args.resume and path.exists()):save(path,wire(repeat(item,lib)))
                print(i+1,*item[:2],round(perf_counter()-timer,1),flush=True)
        require(panel==plan(),"source changed during replay")
    except Exception as exc:
        log=OUT/"failures.jsonl"
        log.parent.mkdir(exist_ok=True,parents=True)
        with log.open("ab") as f:f.write(wire(dict(stage="repeat",item=current,error=repr(exc)))+b"\n")
        raise


if __name__=="__main__":main()
