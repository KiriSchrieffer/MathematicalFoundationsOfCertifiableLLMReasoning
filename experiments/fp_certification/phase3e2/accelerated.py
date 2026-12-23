"""Fast dyadic tables for the fixed 4-64-d32 problem. No truth dependency.

The native backend is optional for extreme exponent spreads; it declines
an unsupported compact representation before any fixed-width operation.
"""
from contextlib import contextmanager
import ctypes as C
from hashlib import sha256
from math import prod
from pathlib import Path
from time import perf_counter
import os
import shutil
import subprocess
import tempfile

import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import Kernel,require
from ..phase3d import engine
from ..phase3d.tables import BITS,Q,N
from ..phase3d2 import rebuild, fresh, experiment, cells, half

HERE=Path(__file__).resolve().parent
I=fp.ONE
FLAG=(1<<64)-1
SWITCH=0x3f800000


def _arr(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype,flags="C_CONTIGUOUS")


@contextmanager
def build():
    start=perf_counter()
    win=os.name=="nt"
    cc=shutil.which(os.environ.get("CXX","g++"))
    if not cc:raise RuntimeError("g++ with signed 128-bit integers and GMP required")
    with tempfile.TemporaryDirectory() as d:
        flags=engine.FLAGS+(["-static"] if win else ["-fPIC"])
        path=Path(d)/("tables.dll" if win else "tables.so")
        subprocess.run([cc,*flags,str(HERE/"native.cpp"),"-lgmp","-o",str(path)],check=True)
        lib=C.CDLL(str(path))
        i64,u64,u32,u8=map(_arr,[np.int64,np.uint64,np.uint32,np.uint8])
        pts=C.POINTER(C.c_void_p)
        i=C.c_int
        lib.gap_batch.argtypes=[u64,u64,i,u32,i]
        lib.make_exp.argtypes=[u64,i64,i64,i,i,i,i64,u8,i64,u32]
        lib.project64.argtypes=[i64,i64,u64,u64,i,i,i,i,C.POINTER(C.c_char_p),i64,i64,i64,i64]
        lib.f4_windows.argtypes=[pts,i64,i,i64,i,i,u8,i64]
        lib.coefficients_on_slots.argtypes=[pts,i,i64,u8,i64,i64,i64]
        for fn in ("gap_batch","make_exp","project64","f4_windows","coefficients_on_slots"):
            getattr(lib,fn).restype=i
        lib.build_info=dict(seconds=perf_counter()-start,flags=flags,
            compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
            source=sha256((HERE/"native.cpp").read_bytes()).hexdigest())
        try:
            yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def grid():
    """Outward bracket for each exp(-j/32). No host exponential or logarithm."""
    n=384
    a,b=fp._exp_bounds(I//32,n,64)
    require(0<a<b<1<<n,"unit step enclosure")
    lo=hi=1<<n
    out=[]
    for j in range(150*32):
        drop=lo.bit_length()-62
        require(drop>=0,"exp grid underflow")
        l=lo>>drop
        r=-((-hi)>>drop)
        require(1<<61<=l<=r<1<<63 and n-drop>=61,"grid scale")
        out.append((l,r,n-drop))
        lo=(lo*a)>>n
        hi=-((-hi*b)>>n)
    return np.array(out,np.uint64)


def _trim(matrix,bound):
    x=1<<bound
    for row in matrix:
        for v in row:x|=abs(v)
    return (x&-x).bit_length()-1


def _trimmed(matrix,p):
    return [[v>>p for v in r] for r in matrix]


def _pack(rows):
    return np.asarray([[(abs(x)&FLAG,abs(x)>>64,int(x<0)) for x in r] for r in rows],np.uint64)


def _max(rows):return max(abs(x) for r in rows for x in r)


def compact(lib,k):
    # r, U are on the I^-1 lattice and VO,Z on I^-2.
    require((k.k,k.v,k.d)==(4,64,32),"projection shape")
    u=list(zip(*k.columns,strict=True))
    vo,z=sum(k.vo,[]),sum(k.z,[])
    tr,tu=_trim(k.r,127),_trim(u,127)
    to=min(_trim(vo,276),_trim(z,276))
    r=_trimmed(k.r,tr)
    u=_trimmed(u,tu)
    vo,z=_trimmed(vo,to),_trimmed(z,to)
    if not (_max(u)<(1<<62) and _max(r)<(1<<62) and
            max(_max(vo),_max(z))<1<<125 and
            64*max(_max(r),_max(vo),_max(z))*_max(u)<1<<126 and
            0<=254-tr-tu<127 and 0<=403-to-tu<127):
        return None
    L=k.coeff[0]*I**2
    require(L>0 and L&(L-1)==0 and len(k.coeff)==71,"kernel projection scale")
    storage=[format(v,"x").encode() for v in k.coeff]
    c=(C.c_char_p*len(storage))(*storage)
    a=np.zeros((64,64,64),np.int64)
    b=np.zeros((64,4,64,64),np.int64)
    ca,eb=np.zeros_like(a),np.zeros_like(b)
    code=lib.project64(np.asarray(r,np.int64),np.asarray(u,np.int64),_pack(vo),_pack(z),
                       tr,tu,to,L.bit_length()-1-BITS,c,a,b,ca,eb)
    require(code==0,f"exact dyadic projection status {code}")
    # Only solver 4 is invoked. The unused single-column views are never read.
    return dict(a=a,b=b,C=ca,E=eb,scores=k.scores,acol=np.zeros((64,64),np.int64),
                bcol=np.zeros((4,64,64),np.int64),Ccol=np.zeros((64,64),np.int64),
                Ecol=np.zeros((4,64,64),np.int64))


class Evaluator(rebuild._Evaluator):
    def fill(self):
        self.codes=np.zeros_like(self.ready,dtype=np.uint32)
        p=149-_trim(self.scores,144)
        compact_scores=_trimmed(self.scores,149-p)
        use=p<=58 and _max(compact_scores)<1<<62
        if use:
            a=np.asarray(compact_scores,np.int64)
            ordered=np.zeros_like(a)
            for q,row in enumerate(self.unique):
                ordered[q,:len(row)]=[s>>(149-p) for s in row]
            n=self.lib.make_exp(grid(),a,ordered,p,64,N,self.tables[0],self.ready,self.bounds,self.codes)
            require(n>=0,"negative or invalid exponential gap")
            missing=np.argwhere(self.codes>SWITCH)
            require(len(missing)==n,"unresolved count")
        else:
            missing=np.argwhere(self.ready)
        for q,pivot,t in missing.tolist():
            z=fp.rn(self.scores[q][t]-self.unique[q][pivot])
            value=fp.exp_neg(z)
            self.codes[q,pivot,t]=rebuild._payload(value)
            self.bounds[q,pivot,t,:2]=[value>>105,-((-value)>>105)]
        require(self.codes.max()<=SWITCH,"encoded weight")
        self.exp_misses=len(missing)
        self.ready[self.ready!=0]=2

    def initial(self):
        full=np.empty((len(self.groups),7),dtype=np.int64)
        full[:,0]=np.arange(len(full))
        full[:,1:4],full[:,4:7]=0,63
        census=self.run(full,discover=True)
        require(np.array_equal(census[:,0],self.expected) and int(census[:,0].sum())==64**4,
                "wrong domain census")
        self.fill()
        answer=self.run(full)
        require(np.array_equal(answer[:,:2],census[:,:2]),"split inconsistency")
        return answer


def local_tables(w,lib):
    k=Kernel(w)
    c=compact(lib,k)
    if c is not None:return c,True
    from ..phase3d.coeff import coefficients
    return coefficients(w,BITS),False


def bulk(w,lib):
    t0=perf_counter()
    mask=rebuild._mask(w)
    inside,outside=rebuild._partition(mask)
    t1=perf_counter()
    c,native=local_tables(w,lib)
    t2=perf_counter()
    ev=Evaluator(lib,c,inside+outside)
    initial=ev.initial()
    t3=perf_counter()
    roots,counters=rebuild._residual(ev,inside,outside,initial)
    counters.update(native=native,mask_sha256=sha256(mask.tobytes()).hexdigest(),
                    initial_sha256=sha256(initial.tobytes()).hexdigest(),
                    exp_pairs=int(np.count_nonzero(ev.ready)),fallback=ev.exp_misses)
    counters.update(mask_s=t1-t0,coeff_s=t2-t1,initial_s=t3-t2,extra_s=perf_counter()-t3)
    return roots,ev,counters


def local_cells(roots,ev):
    """Materialize only live coordinates. Expensive terms shared across boxes."""
    heads=[{v:i for i,v in enumerate(row)} for row in ev.unique]
    indices={}
    start=[]
    # The s table includes 64 versions of the last slot. Only q is reachable.
    scores=[[[int(x) for x in a[i*64:(i+1)*64]] for i in range(3)]+[[a[192]]*64] for a in ev.scores]
    for root,axes,q,m,M in fresh.all_cells(roots,scores):
        p=heads[q][M]
        ids=[[indices.setdefault((q,m,p,i*64+t),len(indices)) for t in opts]
             for i,opts in enumerate(axes)]
        start.append((root,axes,ids,m))
    key=np.asarray(list(indices),np.int64).reshape((-1,4))
    all_edges=[np.empty((len(key),64),np.int64) for _ in range(3)]
    if len(key):
        require(ev.lib.coefficients_on_slots(ev.ptrs,len(key),key,ev.ready,*all_edges)==0,
                "invalid edge address")
        for edges in all_edges:
            require(-(1<<59)<edges.min()<=edges.max()<1<<59,"addition range")
        require((all_edges[0]<=all_edges[1]).all(),"penalty direction")
        require((all_edges[0]+all_edges[2]<=0).all(),"contradictory directions")
    return (start,*all_edges)
