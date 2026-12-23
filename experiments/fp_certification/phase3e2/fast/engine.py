"""Raw model reconstruction. Solver and verifier use different native translations."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from pathlib import Path
import ctypes as ct
import os,shutil,tempfile,subprocess
import numpy as np
from ..scale import engine as sc
from . import columns as col
from .. import accelerated as ac
from ..scripts.restore import ROOT,digest
from ...phase3c import arithmetic as fp
from ...phase3c.checker import decode,validate,dot,require,ONE

HERE=ROOT/"fast"
Q=sc.Q
FLAGS=["-std=c++17","-O3","-Wall","-Wextra","-mavx2","-mpopcnt","-mno-fma",
       "-fno-fast-math","-ffp-contract=off","-mfpmath=sse","-shared"]


@contextmanager
def build(cached=True,columns=False,parallel=False,gate=False,standalone=False):
    t=perf_counter()
    features=np.core._multiarray_umath.__cpu_features__
    require(features.get("AVX2") and features.get("POPCNT"),"AVX2 and POPCNT needed")
    compiler=shutil.which(os.environ.get("CXX","g++"))
    if not compiler:raise RuntimeError("a C++17 compiler with GMP required")
    win=os.name=="nt"
    flags=FLAGS+(["-static"] if win else ["-fPIC"])+(["-DTRANSPOSE_V2"] if cached else [])
    require(not gate or (cached and columns),"gate needs both column views")
    if gate:flags+=["-DTOP_GATE"]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/("sparse.dll" if win else "sparse.so")
        files=[HERE/"propose.cpp",HERE/"interval.cpp",HERE/"ids.cpp",ROOT/"verification/sparse.cpp",HERE/"columns.cpp"]
        unit_sha=None
        if standalone:
            require(columns and not parallel,"standalone is for the column-only pathway")
            from .standalone import source
            unit=Path(tmp)/"shared.cpp"
            unit.write_bytes(source().encode("utf8"))
            unit_sha=digest(unit)
            inputs=[str(unit)]
        elif parallel:
            def compile_file(src):
                dst=Path(tmp)/(src.stem+".o")
                options=[opt for opt in flags if opt not in ("-static","-shared")]
                subprocess.run([compiler,*options,"-c",str(src),"-o",str(dst)],check=True)
                return str(dst)
            with ThreadPoolExecutor(max_workers=len(files)) as pool:
                inputs=list(pool.map(compile_file,files))
        else:inputs=list(map(str,files))
        subprocess.run([compiler,*flags,*inputs,"-lgmp","-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        lib.cached=cached
        lib.columns=bool(columns)
        lib.gate=bool(gate)
        ar,ut,fl=map(ac._arr,(np.int64,np.uint64,np.float32))
        i,pts=ct.c_int,ct.POINTER(ct.c_void_p)
        lib.front_eval.argtypes=[i]*3+[fl]*8
        lib.raw_last.argtypes=[i]*4+[ct.c_uint64,ut]+[fl]*6
        if not standalone:
            lib.project_dim.argtypes=[i]*3+[ar,ar,ut,ut]+[i]*4+[ct.POINTER(ct.c_char_p)]+[ar]*4
            lib.project_dim.restype=i
        lib.column_project.argtypes=[i]*3+[ar,ar,ut,ut]+[i]*4+[ct.POINTER(ct.c_char_p)]+[ar]*2
        lib.column_project.restype=i
        lib.weight_row.argtypes=[i]*4+[ar,ut,ar]
        lib.propose.argtypes=[i,i,i,pts,ar,ut,i,ar]
        lib.replay_sparse.argtypes=[i,i,i,pts,ar,i,ut,ar]
        lib.materialize.argtypes=[i,i,i,ut,i,ac._arr(np.int16),i,ac._arr(np.uint32),i]
        lib.materialize.restype=i
        for fn in ("front_eval","raw_last","weight_row","propose","replay_sparse"):
            getattr(lib,fn).restype=i
        lib.grid=ac.grid()
        lib.meta=dict(compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                      flags=flags,parallel_compile=parallel,unit_sha256=unit_sha,
                      compile=perf_counter()-t,sources={f.relative_to(ROOT).as_posix():digest(f)
                      for f in files+[HERE/"local.hpp",HERE/"gate.hpp",ROOT/"verification/gate.hpp",
                                      ROOT/"verification/scale.cpp",ROOT/"scale/scale.cpp",ROOT/"native.cpp"]})
        try:yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def unpack(a):
    return [[decode(v) for v in row] for row in a.view("<u4").tolist()]


@dataclass
class Model:
    lib:object
    w:dict
    t:object
    raw:dict
    front:tuple
    residual:np.ndarray
    values:np.ndarray
    info:dict


def front(lib,w,k,v,d):
    # Binary32 dyadics represented exactly in binary64. No computed
    # endpoint is ever converted through binary64.
    raw={n:(np.asarray(x,dtype=np.float64)/float(ONE)).astype("<f4") for n,x in w.items()}
    # The front and projection coefficients are built from exact bit values.
    require(all(unpack(x)==w[key] for key,x in raw.items()),"lost input payload")
    r=np.empty((v,d),np.float32)
    s=np.empty((v,k,v),np.float32)
    y=np.empty((k,v,d),np.float32)
    status=lib.front_eval(k,v,d,*(raw[c] for c in "EPQKV"),r,s,y)
    require(status==0 and all(np.isfinite(z).all() for z in (r,s,y)),"nonfinite or unsupported front")
    data=unpack(r),[unpack(a) for a in s],[unpack(b) for b in y]
    return raw,r,y,data


class Projection:
    """The Phase 3B expressions with a single denominator, starting at the hardware front."""
    def __init__(self,w,k,v,d,tables):
        r,s,x=tables
        self.k,self.v,self.d=k,v,d
        self.r,self.scores=r,s
        self.columns=list(zip(*w["U"],strict=True))
        ot=list(zip(*w["O"],strict=True))
        absolute=[[abs(a) for a in row] for row in ot]
        matrix=np.asarray(w["O"],dtype=object)
        vectors=np.asarray(x,dtype=object).reshape(k*v,d)
        self.vo=(vectors@matrix).reshape(k,v,d).tolist()
        self.z=(abs(vectors)@abs(matrix)).reshape(k,v,d).tolist()
        # Exact conservative constants, same scale and indexing as phase3c.
        u,h=Fraction(1,2**24),Fraction(1,2**150)
        g=1+u
        gd=g**d-1
        kk=g**(2+k+d)-1
        td=d*g**(d-1)*h
        tk=k*g**(k-1)*h
        hsum=[sum(max(abs(t[j]) for t in layer) for layer in x) for j in range(d)]
        bias=[g**k*h*a/ONE+tk for a in hsum]
        by=[g*(g**d*dot(col,bias)/ONE+td)/ONE for col in absolute]
        s2,s3=Fraction(1,ONE**2),Fraction(1,ONE**3)
        terms=[s2,s2*u,s2*g*gd,2*td,s3,s3*kk,s3*gd*(1+kk)]+by+[a*gd for a in by]
        scale=max(p.denominator for p in terms)
        require(scale&(scale-1)==0 and all(scale%p.denominator==0 for p in terms),"coeff scale")
        self.coeff=[p.numerator*(scale//p.denominator) for p in terms]


def prepare(lib,w,compare=False):
    a=perf_counter()
    k,v,d=validate(w)
    require(3<=k<=5 and 2<=v<=64 and 2<=d<=128,"sparse shape")
    require(all(abs(x)<=4096*ONE for row in w.values() for col in row for x in col),"range premise")
    raw,r,val,data=front(lib,w,k,v,d)
    b=perf_counter()
    projection=Projection(w,k,v,d,data)
    c=perf_counter()
    if lib.columns:
        pair=col.columns(lib,projection)
        parts=tuple(np.ascontiguousarray(x) for x in col.expand(pair))
        mode="shared_columns"
    else:
        parts=sc.vectorized(lib,projection)
        mode="exact_packed"
    if parts is None:
        slow=sc.coefficients(w,44)
        parts=tuple(slow[a] for a in ("a","b","C","E"))
        mode="exact_python"
    delta=np.asarray([[Q*(2**24-1)**p>>(24*p),-((-Q*(2**24+1)**p)>>(24*p))]
                    for p in [k-1]+list(range(k-1,0,-1))],np.int64)
    parts=(*parts,delta)
    for i,(x,shape) in enumerate(zip(parts,[(v,v,v),(v,k,v,v)]*2+[(k,2)],strict=True)):
        limits=((-128*Q,128*Q) if i<2 else (0,Q if i<4 else 2*Q))
        require(x.dtype==np.int64 and x.flags.c_contiguous and x.shape==shape and
                limits[0]<=x.min()<=x.max()<=limits[1],"projection range")
    scores=data[1]
    flat=sum(scores,[])
    shift=ac._trim(flat,144)
    p=149-shift
    require(5<=p<=58 and ac._max(flat)>>shift<1<<62,"score compactness")
    compact=np.asarray([ac._trimmed(row,shift) for row in scores],np.int64)
    require(compact.flags.c_contiguous and compact.shape==(v,k,v),"compact scores")
    if lib.cached:
        require(np.array_equal(parts[2],parts[2].swapaxes(1,2)) and
                np.array_equal(parts[3],parts[3].swapaxes(0,3)),"directional loss symmetry")
        parts=(*parts,np.ascontiguousarray(parts[0].swapaxes(1,2)),np.ascontiguousarray(parts[1].swapaxes(0,3)))
    if lib.gate:
        def endpoints(data):
            return np.ascontiguousarray(np.stack((data[...,0]-data[...,2],data[...,2]-data[...,1]),axis=-1))
        parts=(*parts,endpoints(pair[0]),endpoints(pair[1]))
    ptrs=(ct.c_void_p*len(parts))(*(x.ctypes.data for x in parts))
    d0=perf_counter()
    timing=dict(front=b-a,constants=c-b,projection=d0-c,mode=mode)
    t=sc.Tables(k,v,d,p,compact,parts,ptrs,timing)
    if compare:
        orig=sc.Kernel(w)
        require(fp.front(w)==data and orig.coeff==projection.coeff and orig.vo==projection.vo
                and orig.z==projection.z,"independent front or constants differ")
        original=sc.coefficients(w,44)
        if lib.columns:
            require(all(np.array_equal(x,y) for x,y in zip(pair,col.scalar(projection),strict=True)),
                    "column projection mismatch")
            for i,key in enumerate(("a","b")):
                require(np.all(parts[i]-parts[i+2]<=original[key]-original[("C","E")[i]]),
                        "column triangle violated")
        else:
            require(all(np.array_equal(x,original[name]) for name,x in
                        zip(("a","b","C","E"),parts[:4],strict=True)),"independent projection mismatch")
    return Model(lib,w,t,raw,data,r,val,timing)


def propose_one(model,q,z):
    t=model.t
    require(type(q) is int and 0<=q<t.v and z.shape==(t.v,t.k,t.v,2),"proposal shape")
    size=4096
    totals=np.zeros(11,np.int64)
    for _ in range(2):
        require(size<=10_000_000,"proposal limit exceeded")
        payload=np.empty((size,4),np.uint64)
        count=model.lib.propose(t.k,t.v,q,t.ptrs,z,payload,size,totals)
        require(count>=0,f"sparse proposal {count}")
        if count<=size:
            require(int(totals[0])==t.v**(t.k-1) and int(totals[3]+totals[4])==count,"proposal size")
            return payload[:count].copy(),totals
        size=count
    raise ArithmeticError("result length not repeatable")


def replay_one(model,q,z,payload):
    t=model.t
    require(type(q) is int and 0<=q<t.v and z.shape==(t.v,t.k,t.v,2) and
            payload.ndim==2 and payload.shape[1]==4 and payload.dtype==np.uint64 and
            payload.flags.c_contiguous and len(payload)<=10_000_000,"checker shape")
    payload=np.require(payload,requirements=["C","A"])
    tally=np.zeros(4,np.int64)
    code=model.lib.replay_sparse(t.k,t.v,q,t.ptrs,z,len(payload),payload,tally)
    require(code==0,f"independent sparse verification status {code}")
    return tally
