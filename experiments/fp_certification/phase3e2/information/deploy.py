"""Gate/witness interface on finite model-derived products, without any F0 argument."""
from collections import Counter,deque
from contextlib import contextmanager
from fractions import Fraction
from array import array
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import ctypes as ct
import tempfile,subprocess,os,shutil
import io,gzip
import numpy as np
from .strategy import (Online,check,value,volume_curve,optimal,limits,size,
                       anytime,equal_groups,split,floor_ratio)
from ..fast import engine as f
from ..pipeline import write,wire,signature,require

HERE=Path(__file__).resolve().parent
N=64**4
SHAPES=((8,8),(3,5))
METHODS=("Boolean","Four","Symbol","Middle","Signal")
BUDGETS=(0,8,32,128,512,2048,8192,32768)


@contextmanager
def build():
    tic=perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        dll=Path(tmp)/("tile.dll" if os.name=="nt" else "tile.so")
        compiler=shutil.which("g++")
        flags=["-O3","-std=c++17","-Wall","-Wextra","-shared","-static" if os.name=="nt" else "-fPIC"]
        subprocess.run([compiler,*flags,str(HERE/"tiles.cpp"),"-o",str(dll)],check=True)
        lib=ct.CDLL(str(dll))
        i=ct.c_int
        a=f.ac._arr(np.int64)
        lib.blocks.argtypes=[i,i,i,ct.POINTER(ct.c_void_p),a,i,a,a]
        lib.blocks.restype=i
        with f.build(standalone=True,columns=True,gate=True) as kernel:
            try:yield lib,kernel,dict(compile=perf_counter()-tic,flags=flags,gate=kernel.meta)
            finally:
                if os.name=="nt":
                    import _ctypes
                    _ctypes.FreeLibrary(lib._handle)


def tile_data(lib,model,shape):
    a,b=shape
    require(shape in SHAPES and (model.t.k,model.t.v)==(4,64),"cohort")
    table=[]
    sizes=[]
    covered=0
    locations=[]
    currents=sha256()
    for q in range(64):
        z=f.sc.enclosure(model.lib,model.t,q)
        capacity=1024
        counts=np.zeros(2,np.int64)
        for repeat in range(2):
            data=np.empty((capacity,7+a+b),np.int64)
            n=lib.blocks(q,a,b,model.t.ptrs,z,capacity,data,counts)
            require(0<=n<=64**4,"table capacity")
            if n<=capacity:break
            capacity=n
        check(n<=capacity,"unstable output")
        rowcnt,bad=counts.tolist()
        sizes.append(rowcnt)
        covered+=(rowcnt-bad)*a*b
        old=None
        start=len(table)
        currents.update(counts)
        currents.update(data[:n])
        for row in data[:n].tolist():
            if row[0]!=old:
                require(old is None or row[0]>old,"invalid active sequence")
                old=row[0]
                table.append([])
                locations.append((q,*row[:6]))
            require((q,*row[:6])==locations[-1],"tile key")
            table[-1].append((row[6],tuple(row[7:7+a]),tuple(row[7+a:])))
        require(len(table)-start==bad<=rowcnt,"tile count")
    meta=dict(roots=sum(sizes),dirty=len(table),shape=shape,initial=covered,scope=sum(sizes)*a*b,
              excluded=N-sum(sizes)*a*b,signature=currents.hexdigest(),rows=sizes,
              directions=sum(map(len,table)))
    require(meta["scope"]<=N and covered+len(table)*a*b==meta["scope"],"conservation")
    return meta,table,locations


class Tests:
    """Only scores for the failing directions of each initial tile are retained."""
    def __init__(self,table,need_advice):
        self.z=table
        self.supply={}
        self.advice=need_advice
        self.queries=0
        self.actions=array("I")
        check(self.actions.itemsize==4,"uint32 log")
        self.last=None
        self.work=0

    def __call__(self,root,box):
        x,y=box
        self.queries+=1
        if self.queries>len(self.z):
            tag=sum(1<<t for t in x)+sum(256<<t for t in y)
            if self.last is None:self.last=(root,tag)
            else:
                check(root==self.last[0],"wrong sibling")
                self.actions.extend((root,self.last[1]+(tag<<16)))
                self.last=None
        # Stable direction and coordinate tie-breaking.
        worst=None
        for j,left,right in self.z[root]:
            self.work+=len(x)+len(y)
            a=min(x,key=left.__getitem__)
            b=min(y,key=right.__getitem__)
            value0=left[a]+right[b]
            if worst is None or value0<worst[0]:
                worst=(value0,a,b,left,right)
        if worst[0]>=16:return True
        if self.advice and (len(x)>1 or len(y)>1):self.supply[root,box]=worst
        return False

    def occupied(self,root,box,axis,buckets):
        # The algorithm receives only one class index. It sees neither the
        # selected coordinate nor any score or label of a different bucket.
        witness=self.supply.pop((root,box))[axis+1]
        for i,group in enumerate(buckets):
            if witness in group:return i
        raise ValueError("witness outside axis")

    def signal(self,root,box):
        value0,u,v,left,right=self.supply.pop((root,box))
        possible=[]
        for i,axis in enumerate(box):
            if len(axis)<2:continue
            column=(left,right)[i]
            order=sorted(axis,key=lambda t:(column[t],t))
            first=column[order[0]]
            blocked=sum(value0+column[t]-first<16 for t in axis)
            clear=len(axis)-blocked
            key=Fraction(clear,len(axis)),column[order[-1]]-first,len(axis),-i
            possible.append((key,i,order,blocked if clear else len(axis)//2))
        key,i,order,cut=max(possible)
        return i,tuple(sorted(order[:cut])),tuple(sorted(order[cut:]))


def controls(oracle,shape,n,rule):
    x,y=tuple(range(shape[0])),tuple(range(shape[1]))
    queue=deque()
    unproved=n*len(x)*len(y)
    for i in range(n):
        check(not oracle(i,(x,y)),"clean initial tile carried as failure")
        queue.append((i,(x,y)))
    yield unproved
    while queue:
        root,box=queue.popleft()
        if rule=="Signal":
            i,left,right=oracle.signal(root,box)
        else:
            i=0 if len(box[0])>=len(box[1]) else 1
            k=len(box[i])//2
            left,right=box[i][:k],box[i][k:]
        for hand in (left,right):
            child=split(box,i,hand)
            if oracle(root,child):unproved-=size(child)
            elif size(child)>1:queue.append((root,child))
        yield unproved


def method(table,shape,name):
    start=perf_counter()
    tester=Tests(table,name in ("Four","Symbol","Signal"))
    if name in ("Middle","Signal"):
        seq=controls(tester,shape,len(table),name)
    else:
        cap={"Boolean":2,"Four":4,"Symbol":max(shape)}[name]
        strategy=Online(shape,len(table),cap,tester,tester.occupied)
        seq=strategy.trace()
    profile=np.fromiter(seq,np.uint32)
    cost=len(profile)-1
    check(tester.queries==len(table)+2*cost and len(tester.actions)==cost*2,"bills")
    return dict(cuts=cost,rechecks=tester.queries,directional_visits=tester.work,
                terminal=int(profile[-1]),seconds=perf_counter()-start),tester.actions.tobytes(),profile


def create(model,tiles,dest,shape):
    a=perf_counter()
    meta,table,locations=tile_data(tiles,model,shape)
    fixed=perf_counter()-a
    settings=dict(graph="S1 shared columns Q44 floor16",weight=signature(model.w),initial=meta,
                  location_hash=signature(locations))
    write(dest/"origin.json",wire(settings))
    result={}
    for name in METHODS:
        report,log,profile=method(table,shape,name)
        end=perf_counter()
        write(dest/(name+".gz"),gzip.compress(log,compresslevel=2,mtime=0))
        checksum=sha256(profile).hexdigest()
        result[name]=dict(**report,trace=checksum,artifact=sha256(log).hexdigest(),bytes=(dest/(name+".gz")).stat().st_size,
                       archive_s=perf_counter()-end)
    total=dict(generation_s=perf_counter()-a,setup_s=fixed,settings=settings,results=result)
    write(dest/"seal.json",wire(total))
    return total
