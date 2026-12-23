"""Only the closed confirm_v1/training/4-64 and proof/4-64 panels are mounted here."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import gzip
import os
import psutil

for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

PROC=psutil.Process()
if hasattr(PROC,"cpu_affinity"):
    cpus=PROC.cpu_affinity()
    PROC.cpu_affinity([17 if 17 in cpus else cpus[0]])
import numpy as np

HERE=Path(__file__).resolve().parent
CLOSED=HERE.parents[1]/"results"/"confirm_v1"
TR=CLOSED/"training"/"4-64"
RE=CLOSED/"proof"/"4-64"
I=1<<149
LOCK="cdeb2bf4156d38995f9bcd935e1cbd518b6b33004fa9c1ccfdf1cec9faa53f31"


def need(c,msg):
    if not c:
        raise ArithmeticError(msg)


def sha(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj,separators=(",",":"),ensure_ascii=True,sort_keys=True,allow_nan=False).encode("ascii")


def read(path,expected=None):
    raw=path.read_bytes()
    if expected is not None:
        need(sha(raw)==expected,"digest mismatch: "+str(path))
    return raw


def mem():
    state=PROC.memory_info()
    peak=getattr(state,"peak_wset",state.rss)
    need(peak<1024**3,"memory limit")
    return peak


def output(name,obj,save):
    dest=HERE/name
    data=json.loads(wire(obj))
    if save:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,sort_keys=True,indent=2)
    else:
        need(data==json.loads(read(dest)),"review changed")
    print(name,sha(read(dest)),"worker",PROC.cpu_affinity(),"working_set_peak",mem(),flush=True)


def roster():
    names=[str(i) for i in range(61001,61097)]
    for p in (RE,TR):
        need(sorted(n.name for n in p.iterdir())==names,"different 4-64 roster")
    return list(map(int,names))


def weight_value(float32):
    p,q=float(float32).as_integer_ratio()
    need(I%q==0,"not binary32")
    return p*(I//q)


class Record:
    def __init__(self,seed):
        need(type(seed) is int and 61001<=seed<=61096,"outside closed 4-64 panel")
        self.seed=seed
        self.root=RE/str(seed)
        self.train=TR/str(seed)
        self.status=json.loads(read(self.root/"status.json"))
        need(self.status["status"]=="passed" and self.status["exit"]==0,"unfinished audit")
        self.audit=json.loads(read(self.root/"audit.json",self.status["audit"]))
        self.evidence=json.loads(self.raw("evidence.json"))
        need(not self.evidence["dry"] and self.audit["seal"]==self.audit["digests"]["evidence.json"],"not sealed")
        self.training=json.loads(read(self.train/"training.json",self.evidence["training"]))
        for doc in (self.status,self.audit,self.evidence,self.training):
            need(doc["entry"]["shape"]=="4-64" and doc["entry"]["seed"]==seed,"panel identity")
        self.identity=self.training["weights"]
        need(self.identity==self.audit["weights"]==self.evidence["weights"],"weights")
        self.seal=json.loads(self.raw("original/seal.json"))
        need(self.evidence["old"]["seal"]==self.audit["digests"]["original/seal.json"],"legacy seal")
        self.archive=self.training["sha256"]
        need(self.archive==self.evidence["archive"]==self.audit["archive"],"archive")
        self.weight_bytes=read(self.train/"model.npz",self.archive)

    def weights(self):
        with np.load(BytesIO(self.weight_bytes),allow_pickle=False) as f:
            need(sorted(f.files)==sorted("EPQKVOU"),"weight table keys")
            w={}
            for key in f.files:
                a=f[key]
                need(a.dtype.str=="<f4" and a.ndim==2 and
                     sha(a.tobytes())==self.training["matrix_sha256"][key],"weight content")
                w[key]=[list(map(weight_value,row)) for row in a]
        need(sha(wire(w))==self.identity,"model reconstruction")
        return w

    def raw(self,path):
        return read(self.root/path,self.audit["digests"][path])

    def old_raw(self,name):
        path="original/"+name
        if name in self.seal["files"]:
            need(self.seal["files"][name]==self.audit["digests"][path],"legacy file mismatch")
        return gzip.decompress(self.raw(path))

    def old(self,name):
        return json.loads(self.old_raw(name))

    def failures(self):
        truth=json.loads(self.raw("truth.json"))
        failures=np.load(BytesIO(self.raw("fail.npy")),allow_pickle=False)
        need(truth["weight_sha256"]==self.identity and truth["total"]==64**4 and
            truth["failed"]==len(failures) and truth["ties"]==0 and
            truth["fail_sha256"]==self.audit["digests"]["fail.npy"],"truth identity")
        return {int(x) for x in failures}


def cid(x):
    return sum(v<<(6*(3-i)) for i,v in enumerate(x))


def unpack(mask):
    need(type(mask) is int and 0<mask<1<<64,"bit mask")
    return [i for i in range(64) if mask>>i&1]


def subcell(block,mask):
    axes=[*(unpack(t) for t in mask),block[-1]]
    need(len(axes)==4 and all(set(a)<=set(b) for a,b in zip(axes,block,strict=True)),"foreign subcell")
    return axes
