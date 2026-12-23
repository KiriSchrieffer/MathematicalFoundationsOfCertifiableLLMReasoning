"""Prospective enrollment, model identities, and immutable file conventions."""
import os
for v in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
from pathlib import Path
from hashlib import sha256,md5
from datetime import datetime,timezone
from io import BytesIO
import json
import gzip
import numpy as np
import psutil
from ..pipeline import wire,require,write,signature
from ..scripts.restore import ROOT,OLD,FP,digest
from ..scale import engine as se
from ...phase3c.checker import validate,decode
from ...phase3d2 import lock

OUT=ROOT/"results"/"confirm_v1"
TRAIN=OUT/"training"
LOCK=ROOT/"configs"/"PROSPECTIVE.lock.json"
GROSS=FP.parent/"gross_reproduction"
SIZES=(("4-64",96),("5-64",32),("10-64",32),("20-64",32),("10-128",16))
BOOT=202612222
RESAMPLES=10000
CPU=2
P3F=False


def now():return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def seed_streams(seed):
    # Exact bit convention used by gross_reproduction/scripts/extract.py.
    def reseed(x,tag):
        raw=json.dumps([x,tag],separators=(",",":")).encode("ascii")
        return int.from_bytes(b"\0"+md5(raw).digest()[:3],"little")
    data=reseed(seed,"dataset_seed")
    return dict(model=reseed(seed,"model"),dataset=data,train=reseed(data,"train"),test=reseed(data,"test"))


def queue():
    previous=lock.seeds()
    used=set(previous["prospective"])|{124,125}
    for shape in se.SHAPES:used.update(map(int,se.manifest(shape)))
    streams={v for seed in used for v in seed_streams(seed).values()}
    require(all(seed_streams(int(x))==y for x,y in previous["prospective_derived"].items()),"old seeds")
    out=[]
    skipped=[]
    for offset,(name,n) in enumerate(SIZES):
        seed=61000+1000*offset
        for i in range(n):
            while True:
                seed+=1
                seeds=seed_streams(seed)
                if seed not in used and len(set(seeds.values()))==4 and not streams.intersection(seeds.values()):
                    break
                skipped.append(dict(shape=name,seed=seed,reason="old or overlapping stream"))
            used.add(seed)
            streams.update(seeds.values())
            out.append(dict(shape=name,seed=seed,derived=seeds,index=i))
    return dict(ordered=out,skipped=skipped)


def parts(shape):
    k,v=map(int,shape.split("-"))
    return (k,v,32)


def folder(base,row):return Path(base)/row["shape"]/str(row["seed"])
def read(path):return json.loads(Path(path).read_bytes())
def put(path,obj):write(path,wire(obj))
def gzput(path,obj):write(path,gzip.compress(wire(obj),compresslevel=3,mtime=0))
def gzread(path):return json.loads(gzip.decompress(Path(path).read_bytes()))


def background():
    # Do not schedule work on the logical core used by the paired benchmarks.
    process=psutil.Process()
    permitted=set(process.cpu_affinity())-{CPU}
    if permitted:process.cpu_affinity(sorted(permitted))


def decode_weight(raw,shape):
    w={}
    with np.load(BytesIO(raw),allow_pickle=False) as archive:
        require(sorted(archive.files)==sorted("EPQKVOU"),"invalid weight names")
        for key in archive.files:
            a=archive[key]
            require(a.dtype.str=="<f4" and a.ndim==2,"binary32 matrix required")
            w[key]=[[decode(x) for x in row] for row in a.view("<u4").tolist()]
    require(validate(w)==parts(shape),"architecture mismatch")
    return w


def learner(row):
    base=folder(TRAIN,row)
    record=read(base/"training.json")
    require(record["entry"]==row and record["status"]=="success" and record["attempt"]==1,
            "unusable training attempt")
    expected=record["sha256"]
    def load():
        raw=(base/"model.npz").read_bytes()
        require(sha256(raw).hexdigest()==expected,"weights changed")
        return decode_weight(raw,row["shape"]),expected
    return load
