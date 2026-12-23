"""Budget-aware order certificates. Each root may choose its own rank permutation."""
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from math import comb
import ctypes as ct
import tempfile
import os,subprocess,shutil
import numpy as np
from . import engine as e
from ..pipeline import require,ROOT


@contextmanager
def kernel():
    init=perf_counter()
    win=os.name=="nt"
    with tempfile.TemporaryDirectory() as tmp:
        libfile=Path(tmp)/("choose.dll" if win else "choose.so")
        cc=shutil.which(os.environ.get("CXX","g++"))
        flags=e.FLAGS+(["-static"] if win else ["-fPIC"])
        cmd=[cc,*flags,str(e.P/"choice.cpp"),str(ROOT/"verification/choice.cpp"),"-lgmp","-o",str(libfile)]
        subprocess.run(cmd,check=True)
        lib=ct.CDLL(str(libfile))
        i=ct.c_int
        a,b=e.ac._arr(np.int64),e.ac._arr(np.int16)
        pre=[i,i,i,ct.POINTER(ct.c_void_p),a,b]
        lib.choose.argtypes=pre+[a]
        lib.replay_choices.argtypes=pre
        lib.choose.restype=lib.replay_choices.restype=i
        lib.weight_row.argtypes=[i]*4+[a,e.ac._arr(np.uint64),a]
        lib.project_dim.argtypes=[i]*3+[a,a,e.ac._arr(np.uint64),e.ac._arr(np.uint64)]+[i]*4+[
                                    ct.POINTER(ct.c_char_p)]+[a]*4
        lib.project_dim.restype=lib.weight_row.restype=i
        lib.grid=e.ac.grid()
        lib.meta=dict(compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
                      flags=flags,compile_s=perf_counter()-init)
        try:yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def choose(lib,t,q,z):
    items=np.full((t.v,t.k,t.v,7),-1,np.int16)
    counts=np.zeros(5,np.int64)
    require(type(q) is int and 0<=q<t.v and z.shape==(t.v,t.k,t.v,2),"wrong inputs")
    code=lib.choose(t.k,t.v,q,t.ptrs,z,items,counts)
    require(code==0,f"order solver error {code}")
    return items,counts


def verify(lib,t,q,z,items):
    require(type(q) is int and 0<=q<t.v and z.shape==(t.v,t.k,t.v,2) and
            items.shape==(t.v,t.k,t.v,7) and items.dtype==np.int16 and
            items.flags.c_contiguous,"choice shapes")
    code=lib.replay_choices(t.k,t.v,q,t.ptrs,z,items)
    require(code==0,f"choice verifier error {code}")


def ends(p,m,row):
    """O(m) formulas for C3 at zero, one, two and unlimited cut budgets.
    row[i] = multiplicity of all ranks <= i in this root.
    """
    s=len(p)
    if not s:return [0]*4
    if s==m:return [row[m]]*4
    suffix=0
    for z in reversed(p):
        if z!=m-suffix:break
        suffix+=1
    tail=row[m]-row[m-suffix]
    best=tail+row[s-suffix]
    total=0
    for i,x in enumerate(p):
        best=max(best,row[x+s-i-1]-row[x-1])
        total+=row[x]-row[x-1]
    return [0,max(tail,row[s]),best,total]


def pop(mask):
    return [i+1 for i,x in enumerate(mask) if x]


def census(k,v,q,items):
    result=Counter()
    wc=[[comb(k-1,n)*x**n for x in range(v)] for n in range(k)]
    for m in range(q,v):
        first=int(items[m,0,0,2])
        result["inputs"]+=1
        result["empty_accepted"]+=first
        for key in ("natural","chain","peel","adaptive","upper"):
            for phase in ("0","1","2","full"):
                result[key+"_"+phase]+=first
        if not m:continue
        for n in range(1,k-int(m>q)):
            rows=items[m,n,:m].T.tolist()
            _,target,normal,_,chain,_,greedy=rows
            caps=[x for x in target if x>0]
            positions=[pop(z) for z in (normal,chain,greedy)]
            weight=wc[n]
            degree=ends(caps,m,weight)
            if n==1:
                # For n=1 the weight is constant, even if the ordering
                # places incompatible singletons first or last.
                require(len(positions[0])==len(caps),"n=1 support")
            mass=weight[m]
            result["inputs"]+=mass
            result["roots"]+=1
            result["rank_cells"]+=m
            result["exposed"]+=int(degree[0]==0 and degree[-1]>0)
            result["exposed_mass"]+=int(degree[0]==0 and degree[-1]>0)*mass
            result["all_budgets_tight"]+=int(any(x==caps for x in positions))
            if degree[0]==0 and degree[-1]>0:
                result["exposed_tight"]+=int(any(x==caps for x in positions))
            result["no_heterogeneous"]+=int(len(caps)==0)
            scores=[ends(x,m,weight) for x in positions]
            for i,key in enumerate(("0","1","2","full")):
                upper=degree[i]
                options=[x[i] for x in scores]
                for name,val in zip(("natural","chain","peel"),options,strict=True):
                    result[name+"_"+key]+=val
                best=max(options)
                require(best<=upper,"upper estimate beaten")
                result["adaptive_"+key]+=best
                result["upper_"+key]+=upper
                result["exact_"+key]+=int(best==upper)
                result["winner_"+key+"_"+str(options.index(best))]+=1
    return result
