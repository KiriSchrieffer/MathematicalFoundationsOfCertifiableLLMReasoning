"""Shape-generic K4 direct FP32 oracle with the frozen F0's exponent primitive."""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from time import perf_counter,process_time
import shutil
import subprocess
import tempfile
import os

import numpy as np

from ..exhaustive import engine as fixed
from ...phase3c.checker import validate, require


SRC=Path(__file__).with_name("width.cpp")


def attach(path,meta):
    require(fixed.digest(path)==meta["binary"],"oracle binary changed")
    lib=fixed.bind(path,meta)
    i=ct.c_int
    f32,u32,u64=(np.ctypeslib.ndpointer(dtype=d,flags="C_CONTIGUOUS") for d in (np.float32,np.uint32,np.uint64))
    lib.width_front.argtypes=[i,i]+[f32]*8
    lib.width_weights.argtypes=[i,f32,f32,u64]
    lib.width_scan.argtypes=[i,i]+[f32]*6+[u64,u64]
    lib.width_ids.argtypes=[i,u64,u32,i]
    for name in ("width_front","width_weights","width_scan","width_ids"):
        getattr(lib,name).restype=i
    return lib


@contextmanager
def build():
    init=perf_counter()
    compiler=shutil.which(os.environ.get("CXX","g++"))
    if compiler is None:
        raise RuntimeError("GMP and MPFR compiler missing")
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/("width.dll" if os.name=="nt" else "width.so")
        subprocess.run([compiler,*fixed.FLAGS,str(SRC),"-o",str(path),"-lmpfr","-lgmp"],check=True)
        elapsed=perf_counter()-init
        asm=subprocess.check_output([shutil.which("objdump"),"-d",str(path)],text=True)
        require(not any(term in asm for term in ("vfmadd","vfmsub","vfnmadd","vfnmsub")),"FMA detected")
        meta=dict(seconds=elapsed,compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                  flags=fixed.FLAGS,source=fixed.digest(SRC),included=fixed.digest(fixed.SRC),
                  binary=fixed.digest(path),fma=False)
        lib=attach(path,meta)
        try:
            yield lib
        finally:
            fixed.close(lib)


def front(lib,w):
    k,v,d=validate(w)
    require(k==4 and ((d==32 and v in (16,32,48,64)) or (v==64 and d==128)), "oracle shape")
    packed={name:fixed.as_float(value) for name,value in w.items()}
    r=np.empty((v,d),np.float32)
    s=np.empty((v,k,v),np.float32)
    x=np.empty((k,v,d),np.float32)
    require(lib.width_front(v,d,*(packed[n] for n in "EPQKV"),r,s,x)==0,"oracle frontend")
    return (r,s,x),packed


def scan(lib,loader):
    t0=perf_counter()
    c0=process_time()
    w,source=loader()
    v,d=len(w["E"]),len(w["O"])
    t1=perf_counter()
    if (v,d)==(64,32):
        data=fixed.scan(lib,w,strict_only=True)
        records=data.pop("failed")
        require(data.pop("low") is None,"unexpected auxiliary rows")
        body=dict(fixed=True,timing=data["timing"],target_ties=data["target_ties"],
                  strict_wrong=data["strict_wrong"],fallbacks=data["mpfr_fallbacks"])
    else:
        (r,s,x),packed=front(lib,w)
        t2=perf_counter()
        lut=np.empty((v,3*v+1,3*v+1),np.float32)
        info=np.zeros(2,np.uint64)
        require(lib.width_weights(v,s,lut,info)==0,"oracle exponent")
        t3=perf_counter()
        output=np.zeros(v**3,np.uint64)
        ties=np.zeros(1,np.uint64)
        require(lib.width_scan(v,d,r,s,x,lut,packed["O"],packed["U"],output,ties)==0,"oracle scan")
        t4=perf_counter()
        count=int(lib.population(output,len(output)))
        records=np.empty(count,np.uint32)
        require(lib.width_ids(v,output,records,count)==count,"oracle extraction")
        body=dict(fixed=False,timing=dict(front=t2-t1,exponent=t3-t2,scan=t4-t3,compact=perf_counter()-t4),
                  target_ties=int(ties[0]),strict_wrong=count-int(ties[0]),fallbacks=int(info[1]))
    body.update(load_s=t1-t0,total_s=perf_counter()-t0,cpu_s=process_time()-c0,source=source)
    require(not len(records) or (int(records[-1])<v**4 and np.all(records[1:]>records[:-1])),"IDs")
    body.update(strict=v**4-len(records),failed=len(records),raw_ids=sha256(records).hexdigest())
    return body,records
