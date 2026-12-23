"""Build local bounds from raw binary32 payloads, verify all ranks independently."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import ctypes as ct
import tempfile
import shutil
import subprocess
import os
import json
import numpy as np

from .. import accelerated as ac
from ..scripts.restore import ROOT,digest
from ...phase3c.checker import OLD,Kernel,require,decode,ONE,validate
from ...phase3d.coeff import coefficients
from ...phase3d.engine import FLAGS

P=ROOT/"scale"
SHAPES={
    "4-64":"dfdf2bbcc0f1c58d2593fb9907f8aac601115c4039c6ac53b539fd710cac02d5",
    "5-64":"23e55c34d842d4573a2a612abf6867d45ae2ba4d4d222fbd6562e00cab16782d",
    "10-64":"c88286c771acbdd6999bde67192f0f257ed100a4c879a81329bd52fb981c758c",
    "20-64":"d1be2ccbed96fb8b2e3ccecac91369b6521c3a6e5b97cb9aa7cec35a0962f28e",
    "10-128":"7c0ae09b02870ca4099fc3c5c5dfb4c8e32b5fbdf34ffd43e5f444b8f1346d29"}
Q=1<<44
BIG=1<<61


def manifest(name):
    f=OLD/"models"/(name+".json")
    raw=f.read_bytes()
    require(sha256(raw).hexdigest()==SHAPES[name],"archive manifest")
    return json.loads(raw)["models"]


def weights(name,seed):
    m=manifest(name)
    entry=m[str(seed)]
    data=(OLD/f"models/{name}-{seed}.npz").read_bytes()
    require(entry["seed"]==seed and sha256(data).hexdigest()==entry["sha256"],"model hash")
    w={}
    with np.load(BytesIO(data),allow_pickle=False) as f:
        require(sorted(f.files)==sorted("EPQKVOU"),"archives")
        for key in f.files:
            a=f[key]
            require(a.ndim==2 and a.dtype.str=="<f4","expected binary32")
            w[key]=[[decode(x) for x in row] for row in a.view("<u4").tolist()]
    require(validate(w)==(*map(int,name.split("-")),32),"shape")
    return w,entry["sha256"]


@contextmanager
def build():
    init=perf_counter()
    cc=shutil.which(os.environ.get("CXX","g++"))
    if not cc:raise RuntimeError("GMP and g++ required")
    win=os.name=="nt"
    flags=FLAGS+(["-static"] if win else ["-fPIC"])
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/("scale.dll" if win else "scale.so")
        native=[P/"scale.cpp",ROOT/"verification/scale.cpp"]
        subprocess.run([cc,*flags,*map(str,native),"-lgmp","-o",str(f)],check=True)
        lib=ct.CDLL(str(f))
        ar,ut=map(ac._arr,(np.int64,np.uint64))
        i=ct.c_int
        lib.project_dim.argtypes=[i]*3+[ar,ar,ut,ut]+[i]*4+[ct.POINTER(ct.c_char_p)]+[ar]*4
        lib.weight_row.argtypes=[i]*4+[ar,ut,ar]
        lib.weight_batch.argtypes=[i,ut,ut,i,ar]
        lib.coarse_row.argtypes=[i]*3+[ct.POINTER(ct.c_void_p),ar,ar]
        lib.coarse_row.restype=i
        for fun in (lib.prove_row,lib.check_row):
            fun.argtypes=[i]*4+[ct.POINTER(ct.c_void_p)]+[ar]*3
        for fn in (lib.project_dim,lib.weight_row,lib.weight_batch,lib.prove_row,lib.check_row):
            fn.restype=i
        lib.grid=ac.grid()
        lib.meta=dict(compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
                      sources={x.relative_to(ROOT).as_posix():digest(x) for x in native},
                      flags=flags,compile_s=perf_counter()-init)
        try:yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def vectorized(lib,f):
    k,v,d=f.k,f.v,f.d
    vo,z=sum(f.vo,[]),sum(f.z,[])
    u=list(zip(*f.columns,strict=True))
    tr,tu=ac._trim(f.r,127),ac._trim(u,127)
    to=min(ac._trim(vo,276),ac._trim(z,276))
    r,u,vo,z=[ac._trimmed(a,b) for a,b in ((f.r,tr),(u,tu),(vo,to),(z,to))]
    m=max(ac._max(vo),ac._max(z))
    if not (ac._max(r)<1<<62 and ac._max(u)<1<<62 and m<1<<125 and
            2*d*max(m,ac._max(r))*ac._max(u)<1<<126 and
            0<=254-tr-tu<127 and 0<=403-to-tu<127):
        return None
    scale=f.coeff[0]*ONE**2
    require(scale>0 and scale&(scale-1)==0 and len(f.coeff)==7+2*d,"projection")
    low=[format(v,"x").encode("ascii") for v in f.coeff]
    coeff=(ct.c_char_p*len(low))(*low)
    a,b=np.zeros((v,v,v),np.int64),np.zeros((v,k,v,v),np.int64)
    ca,eb=np.zeros_like(a),np.zeros_like(b)
    status=lib.project_dim(k,v,d,np.asarray(r,np.int64),np.asarray(u,np.int64),ac._pack(vo),ac._pack(z),
                           tr,tu,to,scale.bit_length()-1-44,coeff,a,b,ca,eb)
    require(status==0,f"projection error {status}")
    return a,b,ca,eb


@dataclass
class Tables:
    k:int
    v:int
    d:int
    p:int
    scores:np.ndarray
    parts:tuple
    ptrs:object
    timing:dict


def prepare(lib,w,python=False):
    start=perf_counter()
    k,v,d=validate(w)
    require(v<=128 and d<=128,"native shape")
    if not python:
        f=Kernel(w)
        ready=perf_counter()
        arrays=vectorized(lib,f)
        if arrays is not None:scores=f.scores
    if python or arrays is None:
        data=coefficients(w,44)
        ready=perf_counter()
        scores=data.pop("scores")
        arrays=tuple(data[key] for key in ("a","b","C","E"))
        python=True
    delta=np.asarray([[Q*(2**24-1)**p>>(24*p),-((-Q*(2**24+1)**p)>>(24*p))]
                     for p in [k-1]+list(range(k-1,0,-1))],dtype=np.int64)
    parts=(*arrays,delta)
    for i,(x,shape) in enumerate(zip(parts,[(v,v,v),(v,k,v,v)]*2+[(k,2)],strict=True)):
        require(x.shape==shape and x.dtype==np.int64 and x.flags.c_contiguous,"table shape")
        a,b=((-128*Q,128*Q) if i<2 else (0,Q if i<4 else 2*Q))
        require(a<=x.min()<=x.max()<=b,"unsafe table")
    trim=ac._trim(sum(scores,[]),144)
    p=149-trim
    require(5<=p<=58 and ac._max(sum(scores,[]))>>trim<1<<62,"unsupported score spread")
    compact=np.array([ac._trimmed(rows,trim) for rows in scores],np.int64)
    require(compact.shape==(v,k,v) and compact.flags.c_contiguous,"score shape")
    ptrs=(ct.c_void_p*5)(*(x.ctypes.data for x in parts))
    return Tables(k,v,d,p,compact,parts,ptrs,dict(front_s=ready-start,projection_s=perf_counter()-ready,
              python=python,total_s=perf_counter()-start))


def enclosure(lib,t,q):
    require(type(q) is int and 0<=q<t.v,"q")
    z=np.zeros((t.v,t.k,t.v,2),np.int64)
    require(lib.weight_row(t.k,t.v,q,t.p,t.scores[q],lib.grid,z)==0,"bad scaling")
    require(np.all(z[...,0]<=z[...,1]) and z.min()>=0 and z.max()<=Q,"bad weight")
    return z


def run_row(lib,t,z,q,policy,order=None):
    k,v=t.k,t.v
    require(type(q) is int and 0<=q<v and type(policy) is int and policy in (0,1),"bad row")
    require(z.shape==(v,k,v,2) and z.dtype==np.int64 and z.flags.c_contiguous,"weights")
    result=np.full((v,k,v,5),BIG,np.int64)
    if order is None:
        order=np.full((v,v),-1,np.int64)
        code=lib.prove_row(k,v,q,policy,t.ptrs,z,order,result)
    else:
        require(order.shape==(v,v) and order.dtype==np.int64 and order.flags.c_contiguous,"bad order")
        code=lib.check_row(k,v,q,policy,t.ptrs,z,order,result)
    require(code==0,f"rank calculation error {code}")
    joint,sep,signal=result[...,0],result[...,1],result[...,2]
    require(np.all(joint>=sep) and np.all(joint<=signal),"F3/F4 nesting")
    return order,result


def coarse(lib,t,z,q):
    require(type(q) is int and 0<=q<t.v and z.shape==(t.v,t.k,t.v,2) and
            z.dtype==np.int64 and z.flags.c_contiguous,"coarse row")
    a=np.full((t.v,t.k,5),BIG,np.int64)
    require(lib.coarse_row(t.k,t.v,q,t.ptrs,z,a)==0,"coarse projection failure")
    return a
