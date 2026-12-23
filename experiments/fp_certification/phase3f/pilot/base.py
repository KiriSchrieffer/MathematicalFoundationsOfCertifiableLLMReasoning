"""Bindings for read-only design checks. Nothing here can retrain a model."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
from collections import Counter
import ctypes as ct
from contextlib import contextmanager
import csv, io, json, shutil, subprocess, tempfile
from math import comb
import numpy as np
from ...phase3e2.trial import config as cfg
from ...phase3e2.scale import engine as sc, choice

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUT=BASE/"results"
OLD=BASE.parent/"phase3e2"
PANEL=OLD/"results"/"confirm_v1"
ANCHOR="7295c1bd68f53028e0400899a5339b4dc6ce527c50af2facba353de150aad224"
LOCK="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47"
BUDGETS=("0","1","2","full")
SHAPES=(("4-64",96),("5-64",32),("10-64",32),("20-64",32),("10-128",16))


def need(b,reason):
    if not b:raise ValueError(reason)


def h(blob):return sha256(blob).hexdigest()


def wire(x):return json.dumps(x,separators=(",",":"),sort_keys=True,ensure_ascii=True,allow_nan=False).encode("ascii")


def csv_bytes(rows):
    f=io.StringIO(newline="")
    cols=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def archive(p,blob,save):
    need(p.resolve().is_relative_to(OUT.resolve()),"scope")
    if p.exists():
        need(p.read_bytes()==blob,"result drift "+str(p))
    elif save:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as f:f.write(blob)
    else:raise FileNotFoundError(p)


@lru_cache(1)
def index():
    raw=(OLD/"INVENTORY.json").read_bytes()
    need(h(raw)==ANCHOR,"prior inventory")
    return json.loads(raw)["objects"]


def oldfile(path):
    raw=path.read_bytes()
    key=path.relative_to(OLD).as_posix()
    need([len(raw),h(raw)]==index()[key],"bad old file "+key)
    return raw


def cohort(*, enrollment_only=False):
    raw=oldfile(OLD/"configs"/"PROSPECTIVE.lock.json")
    need(h(raw)==LOCK,"main enrollment")
    p=json.loads(raw)["protocol"]
    rows=p["enrollment"]["ordered"]
    need(Counter(e["shape"] for e in rows)==dict(SHAPES) and
         len({e["seed"] for e in rows})==len(rows),"sample plan")
    # The residual pass needs only the byte-locked enrollment list. It can
    # cross-check prior source hashes against the pinned inventory without
    # opening any historical experimental result to compute its hash.
    for k,s in p["sources"].items():
        if enrollment_only and "results" in Path(k).parts:
            need(index()[k][1]==s,k)
        else:
            need(h((OLD/k).read_bytes())==s,k)
    return rows


def load(e):
    sh=e["shape"]
    tr=PANEL/"training"/sh/str(e["seed"])
    w0=oldfile(tr/"model.npz")
    w=cfg.decode_weight(w0,sh)
    signature=h(wire(w))
    tr0=json.loads(oldfile(tr/"training.json"))
    need(tr0["entry"]==e and tr0["attempt"]==1 and tr0["status"]=="success" and
         tr0["sha256"]==h(w0) and tr0["weights"]==signature,"training archive")
    dest=PANEL/"proof"/sh/str(e["seed"])/"orders"
    record=json.loads(oldfile(dest/"seal.json"))
    k,v=map(int,sh.split("-"))
    need(record["header"]==dict(format="int16-le-m,n,r,7",
          graph="ordered-binary32-rne-gradual-no-fma-crsqrt-crexp-max-strict",
          rule="choice-S1-C3-max-rank-v1",shape=[k,v,32],source=h(w0),weights=signature),"graph")
    return w,dest,record


@contextmanager
def build():
    cc=shutil.which(os.environ.get("CXX","g++"))
    need(cc is not None,"g++ with GMP required")
    win=os.name=="nt"
    flags=list(sc.FLAGS)+(["-static"] if win else ["-fPIC"])
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/("rev.dll" if win else "rev.so")
        subprocess.run([cc,*flags,str(HERE/"reverse.cpp"),"-lgmp","-o",str(path)],check=True)
        a=ct.CDLL(str(path))
        i=ct.c_int
        idx=sc.ac._arr
        common=[i]*3+[ct.POINTER(ct.c_void_p),idx(np.int64)]
        a.project_dim.argtypes=[i]*3+[idx(np.int64)]*2+[idx(np.uint64)]*2+[i]*4+[ct.POINTER(ct.c_char_p)]+[idx(np.int64)]*4
        a.weight_row.argtypes=[i]*4+[idx(np.int64),idx(np.uint64),idx(np.int64)]
        a.negative_row.argtypes=common+[idx(np.uint64),i]
        a.replay_choices.argtypes=common+[idx(np.int16)]
        a.choose.argtypes=common+[idx(np.int16),idx(np.int64)]
        for op in (a.project_dim,a.weight_row,a.negative_row,a.replay_choices,a.choose):
            op.restype=i
        a.grid=sc.ac.grid()
        try:yield a
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(a._handle)


def neg(lib,t,q,z):
    out=np.zeros((t.v,t.k,t.v+1,2),dtype=np.uint64)
    for code in (0,1):
        status=lib.negative_row(t.k,t.v,q,t.ptrs,z,out,code)
        need(status==0,("reverse",q,code,status))
    return out


@lru_cache(None)
def mass(k,n,v):
    return [comb(k-1,n)*r**n for r in range(v+1)]


def endpoints(p,m,W):
    """Rank positions 1..m. Reimplemented via best intervals and two end blocks."""
    s=len(p)
    if s==0:return [0,0,0,0]
    if s==m:return [W[m]]*4
    tail=0
    while tail<s and p[s-tail-1]==m-tail:tail+=1
    end=W[m]-W[m-tail]
    one=max(W[s],end)
    two=end+W[s-tail]
    for i,at in enumerate(p):
        two=max(two,W[at+s-i-1]-W[at-1])
    full=sum(W[at]-W[at-1] for at in p)
    return [0,one,two,full]


def pack(a):
    return np.ascontiguousarray(a[...,0] if a.shape[0]==64 else a,dtype="<u8").tobytes()
