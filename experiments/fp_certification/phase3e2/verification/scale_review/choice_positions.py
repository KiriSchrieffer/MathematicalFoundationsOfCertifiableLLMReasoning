"""Independent DP over accepted bit strings and constructive C3 movement witnesses."""
from contextlib import contextmanager
from functools import lru_cache
import ctypes as C
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from .choice_replay import HERE,require


def changes(w,m):
    return ((w^(w>>1))&((1<<(m-1))-1)).bit_count()


@lru_cache(maxsize=32768)
def energy(m,n):
    return tuple((r+1)**n-r**n for r in range(m))


def gain(p,m,n):
    w=energy(m,n)
    return sum(w[r-1] for r in p)


@lru_cache(maxsize=32768)
def shift(m,p,selected):
    """Map each new position to an old position. Indices in this permutation are zero based."""
    t=len(selected)
    chosen=tuple(r-1 for r in p[len(p)-t:])
    taken=set(chosen)
    rest=iter(r for r in range(m) if r not in taken)
    target={j-1:k for j,k in zip(selected,chosen,strict=True)}
    mapping=tuple(target[j] if j in target else next(rest) for j in range(m))
    require(sorted(mapping)==list(range(m)),"movement is not a permutation")
    prefix=0
    for new,old in enumerate(mapping):
        if new in target:
            require(old in taken and prefix>>old==0,"new predecessor absent in original")
        prefix|=1<<old
    return mapping


def runs(m,n,p):
    """Fixed-order natural benchmark; independent of C3."""
    if not p:return (0,0,0,0)
    if len(p)==m:return (m**n,)*4
    intervals=[]
    start=previous=p[0]
    for j in p[1:]:
        if j!=previous+1:
            intervals.append((start,previous))
            start=j
        previous=j
    intervals.append((start,previous))
    costs=[(int(i>1)+int(j<m),j**n-(i-1)**n) for i,j in intervals]
    endpoint=[q for k,q in costs if k==1]
    return 0,max(endpoint,default=0),max(sum(endpoint),max(q for _,q in costs)),sum(q for _,q in costs)


@contextmanager
def dynamic():
    suffix="dll" if os.name=="nt" else "so"
    cc=shutil.which(os.environ.get("CXX","g++"))
    require(bool(cc),"g++ needed for independent position DP")
    with tempfile.TemporaryDirectory() as folder:
        library=Path(folder)/("position."+suffix)
        flags=["-std=c++17","-O3","-Wall","-Wextra","-shared",
               "-static" if os.name=="nt" else "-fPIC"]
        subprocess.run([cc,*flags,str(HERE/"choice_dp.cpp"),"-o",str(library)],check=True)
        lib=C.CDLL(str(library))
        number=C.c_uint64
        lib.position_dp.argtypes=[C.c_int,C.c_int,C.c_int,C.c_char_p,C.POINTER(number)]
        lib.position_dp.restype=C.c_int
        @lru_cache(maxsize=32768)
        def evaluate(m,n,p):
            if not p:return (0,0,0,0),((),(),(),())
            if m==len(p):
                require(p==tuple(range(1,m+1)),"full support is not sorted")
                return (m**n,)*4,(p,)*4
            out=(number*12)()
            code=lib.position_dp(m,n,len(p),bytes(p),out)
            require(code==0,"DP failure "+str(code))
            scores=[]
            selected=[]
            for b in range(3):
                value=out[4*b]+(out[4*b+1]<<64)
                mask=out[4*b+2]+(out[4*b+3]<<64)
                positions=tuple(r+1 for r in range(m) if mask>>r&1)
                require(gain(positions,m,n)==value and changes(mask,m)<=b and
                        len(positions)<=len(p) and all(x<=y for x,y in
                            zip(reversed(positions),reversed(p))),"invalid DP witness")
                shift(m,p,positions)
                selected.append(positions)
                scores.append(value)
            scores.append(gain(p,m,n))
            selected.append(p)
            require(scores==sorted(scores),"decreasing budget curve")
            return tuple(scores),tuple(selected)
        try:yield evaluate
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def small(evaluate):
    checks=0
    for m in range(1,8):
        for n in (1,2,3,9,19):
            for w in range(1<<m):
                p=tuple(i+1 for i in range(m) if w>>i&1)
                direct=[0]*4
                for r in range(1<<m):
                    chosen=tuple(i+1 for i in range(m) if r>>i&1)
                    if len(chosen)>len(p) or any(x>y for x,y in zip(reversed(chosen),reversed(p))):continue
                    score=gain(chosen,m,n)
                    direct[3]=max(direct[3],score)
                    for b in range(changes(r,m),3):direct[b]=max(direct[b],score)
                require(tuple(direct)==evaluate(m,n,p)[0],"small-domain DP")
                checks+=1
    # Exercise bit positions above 64 and masses above signed 64-bit.
    for m,n in ((127,9),(63,19)):
        p=tuple(range(1,m+1,3))
        scores,_=evaluate(m,n,p)
        require(scores[-1]==sum(t**n-(t-1)**n for t in p),"large-bit weight")
    return checks+2
