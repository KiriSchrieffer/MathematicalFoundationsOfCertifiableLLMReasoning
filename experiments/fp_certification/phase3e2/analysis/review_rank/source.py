"""Independent read-only bindings for the 208 sealed rank jobs; does not import experiment code."""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "OMP_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
import ctypes
import gzip
import json
from hashlib import sha256
from io import BytesIO
from collections import Counter

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"results"/"confirm_v1"
SOURCE="30cb4dffa20f6e00a1ff43f9dae0d371a87a6abc9d8a89361a75b8342ec5ed24"
ORDERS="choice-S1-C3-max-rank-v1"
RANK="scale-v1-S1-rank-F4-F3-u24-a150-grid44-strict40"
GRAPH="ordered-binary32-rne-gradual-no-fma-crsqrt-crexp-max-strict"
DOMAIN={"4-64":96,"5-64":32,"10-64":32,"20-64":32,"10-128":16}


def require(cond,why):
    if not cond:raise ValueError(why)


def check_cpu(cpu):
    require(cpu in (10,13,16),"unexpected core")
    if os.name=="nt":
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),
                                                ctypes.POINTER(ctypes.c_size_t)]
        active=ctypes.c_size_t()
        machine=ctypes.c_size_t()
        require(kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),ctypes.byref(active),
                         ctypes.byref(machine)) and active.value==1<<cpu,"CPU affinity")
    else:
        require(os.sched_getaffinity(0)=={cpu},"CPU affinity")


def digest(x):return sha256(x).hexdigest()


def wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def read(p,expected=None):
    raw=p.read_bytes()
    require(expected is None or digest(raw)==expected,"digest mismatch "+str(p))
    return raw


def output(path,raw):
    require(path.resolve().is_relative_to(HERE),"output scope")
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        require(read(path)==raw,"stored secondary digest differs: "+str(path))
    else:
        with path.open("xb") as stream:stream.write(raw)


def jobs():
    obj=json.loads(read(OLD/"measurement.json",SOURCE))
    rows=obj["records"]
    require(obj["models"]==obj["passed"]==len(rows)==208,"cohort")
    require(Counter(r["entry"]["shape"] for r in rows)==DOMAIN and
            len({(r["entry"]["shape"],r["entry"]["seed"]) for r in rows})==len(rows),"scope")
    for r in rows:
        require(r["status"]=="passed" and not r["exit"] and not r["reason"],"not sealed")
    return rows


def name(job):
    t=job["entry"]
    return t["shape"]+"-"+str(t["seed"])


def decode(code):
    e=(code>>23)&255
    require(e<255,"non-finite weight")
    h=code&((1<<23)-1)
    if e:h=(h|(1<<23))<<(e-1)
    return -h if code>>31 else h


class Evidence:
    def __init__(self,job):
        import numpy as np
        self.job=job
        info=job["entry"]
        self.shape=info["shape"]
        self.seed=info["seed"]
        self.k,self.v=map(int,self.shape.split("-"))
        self.domain=self.v**self.k
        self.folder=q=OLD/"proof"/self.shape/str(self.seed)
        t=OLD/"training"/self.shape/str(self.seed)
        require(json.loads(read(q/"status.json"))==job,"measurement entry")
        a=self.audit=json.loads(read(q/"audit.json",job["audit"]))
        e=self.seal=json.loads(read(q/"evidence.json",a["seal"]))
        tr=json.loads(read(t/"training.json",e["training"]))
        require(tr["entry"]==e["entry"]==a["entry"]==info and tr["status"]=="success" and
                not e["dry"] and not a["dry"],"proof binding")
        require(a["digests"]["evidence.json"]==a["seal"] and tr["sha256"]==e["archive"]==a["archive"],
                "archive binding")
        w={}
        with np.load(BytesIO(read(t/"model.npz",e["archive"])),allow_pickle=False) as f:
            require(sorted(f.files)==sorted("EPQKVOU"),"not 7 weights")
            for k in f.files:
                z=f[k]
                m=self.v if k=="E" else self.k if k=="P" else 32
                n=self.v if k=="U" else 32
                require(z.shape==(m,n) and z.dtype.str=="<f4" and
                        digest(z.tobytes())==tr["matrix_sha256"][k],"tensor")
                w[k]=[[decode(x) for x in row] for row in z.view("<u4").tolist()]
        self.w=w
        self.identity=digest(wire(w))
        require(self.identity==tr["weights"]==e["weights"]==a["weights"],"normalized payload")
        self.rank=json.loads(self.get("rank/seal.json"))
        self.order=json.loads(self.get("orders/seal.json"))
        for tag,filename,d,r in (("scale","rank/seal.json",self.rank,RANK),
                                 ("orders","orders/seal.json",self.order,ORDERS)):
            y=d["header"]
            require(a["digests"][filename]==e["rank"][tag] and y["source"]==e["archive"]
                    and y["shape"]==[self.k,self.v,32] and y["weights"]==self.identity
                    and y["rule"]==r and y["graph"]==GRAPH,"rank source")
        require(self.order["results"]==e["rank"]["actual"] and
                a["digests"]["sample.json.gz"]==a["ranks"]["samples"] and
                a["digests"]["rank/cuts.json.gz"]==e["rank"]["curve"],"census binding")
        self.samples=json.loads(gzip.decompress(self.get("sample.json.gz")))

    def get(self,key):return read(self.folder/key,self.audit["digests"][key])


def report_failure(kind,item,exc):
    with (HERE/("failures_"+kind+".jsonl")).open("ab") as stream:
        stream.write(wire(dict(stage=kind,item=item,error=repr(exc)))+b"\n")
