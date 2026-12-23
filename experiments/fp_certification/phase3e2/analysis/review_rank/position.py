"""Pure rank-budget binary words, stable predecessor movement, set witnesses."""
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from math import comb
import shutil
import subprocess
import tempfile
from source import HERE,ctypes as ct,os,read,require
from layout import widths

DP_SOURCE=HERE.parents[1]/"verification"/"scale_review"/"choice_dp.cpp"
DP_SHA="113d0fed6ff531a5e91b71fb2d98a70b0517ff1e136c5e31d4258834c447662a"


@lru_cache(maxsize=40000)
def remapping(m,p,t):
    if not t or p==t:return tuple(range(m))
    selected=[i-1 for i in p[len(p)-len(t):]]
    idx={j-1:x for j,x in zip(t,selected,strict=True)}
    removed=set(selected)
    other=iter(i for i in range(m) if i not in removed)
    result=[]
    prior=0
    for r in range(m):
        if r in idx:
            token=idx[r]
            require(prior>>token==0,"predecessor superset")
        else:token=next(other)
        prior|=1<<token
        result.append(token)
    require(prior==(1<<m)-1,"reordering")
    return tuple(result)


def nonlinear(n,m,p):
    """Independent endpoint-pair and single-interval enumeration."""
    s=len(p)
    if not s:return (0,0,0,0)
    if s==m:return (m**n,)*4
    prefix=s**n
    right=0
    split=prefix
    for k,t in enumerate(reversed(p),1):
        if t!=m-k+1:break
        right=m**n-(m-k)**n
        split=max(split,right+(s-k)**n)
    two=max(split,max((p[-l]-1+l)**n-(p[-l]-1)**n for l in range(1,s+1)))
    full=sum(i**n-(i-1)**n for i in p)
    return (0,max(right,prefix),two,full)


@contextmanager
def solver():
    read(DP_SOURCE,DP_SHA)
    cc=shutil.which(os.environ.get("CXX","g++"))
    require(cc is not None,"g++ needed")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        libpath=os.path.join(tmp,"dp.dll" if os.name=="nt" else "dp.so")
        subprocess.run([cc,"-std=c++17","-shared","-static" if os.name=="nt" else "-fPIC",
                        "-O3",str(DP_SOURCE),"-o",libpath],check=True)
        lib=ct.CDLL(libpath)
        lib.position_dp.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_char_p,ct.POINTER(ct.c_uint64)]
        lib.position_dp.restype=ct.c_int
        @lru_cache(maxsize=40000)
        def verify(m,n,p):
            if not p:return (0,)*4,((),)*4
            if len(p)==m:
                require(p==tuple(range(1,m+1)),"full labels")
                return (m**n,)*4,(p,)*4
            out=(ct.c_uint64*12)()
            require(lib.position_dp(m,n,len(p),bytes(p),out)==0,"position DP")
            mass=nonlinear(n,m,p)
            movements=[]
            for j in range(3):
                v=out[4*j]+(out[4*j+1]<<64)
                flags=out[4*j+2]+(out[4*j+3]<<64)
                new=tuple(t+1 for t in range(m) if flags>>t&1)
                cost=((flags^(flags>>1))&((1<<(m-1))-1)).bit_count()
                require(cost<=j and v==mass[j]==sum(r**n-(r-1)**n for r in new)
                        and len(new)<=len(p) and all(x<=y for x,y in zip(reversed(new),reversed(p))),
                        "invalid position witness")
                remapping(m,p,new)
                movements.append(new)
            return mass,(*movements,p)
        try:yield verify
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def reorder(order,p,t):
    return order if p==t or not t else [order[i] for i in remapping(len(order),p,t)]


def dominance(order,certified,sub,n):
    """An input witness for sub not being contained in this strategy, if any."""
    positive=set(certified)
    positions={x:i if i in positive else -i for i,x in enumerate(order,1)}
    source,accepted=sub
    selected=set(accepted)
    blocker=0
    for i,x in enumerate(source,1):
        rank=positions[x]
        if i in selected:
            if rank<0:return [x]
            if n>=2 and blocker>rank:return [x,order[blocker-1]]
        if -rank>blocker:blocker=-rank
    return None


def overlap(first,second,n):
    """Count words by their two last labels. Include both labels by subtraction."""
    def rows(policy):
        order,p=policy
        mask=0
        out=[]
        good=set(p)
        for r,x in enumerate(order,1):
            mask|=1<<x
            if r in good:out.append((x,mask))
        return out
    a,b=rows(first),rows(second)
    m=len(first[0])
    powers=[i**n for i in range(m+1)]
    total=0
    for x,s in a:
        for y,t in b:
            if not s>>y&1 or not t>>x&1:continue
            k=(s&t).bit_count()
            total+=powers[k]-powers[k-1] if x==y else powers[k]-2*powers[k-1]+powers[k-2]
    return total
