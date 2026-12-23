"""Full small-domain comparison of the maximum-over-rivals shortcut.

The independent test enumerates input tuples AND rivals. No learned models.
"""
from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import subprocess
import tempfile
import numpy as np

from ...fast import engine as e, columns as col, packet
from .geometry import addresses,check,Q
from .wirecheck import small,custom,validate,rejected
from .geometry import leaf_key


@contextmanager
def extra_masks():
    local=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/("observe.dll" if os.name=="nt" else "observe.so")
        cc=shutil.which(os.environ.get("CXX","g++"))
        subprocess.run([cc,"-O3","-std=c++17","-fno-fast-math","-ffp-contract=off","-shared",
                         "-static" if os.name=="nt" else "-fPIC",str(local/"tap.cpp"),"-o",str(dest)],
                         check=True)
        lib=ct.CDLL(str(dest))
        ar=lambda t:np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS")
        lib.gate_masks.argtypes=[ct.c_int]*3+[ct.POINTER(ct.c_void_p),ar(np.int64),ar(np.uint64)]
        lib.gate_masks.restype=ct.c_int
        try:
            yield lib
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def parts(a,b,delta):
    dense=tuple(np.ascontiguousarray(z) for z in col.expand((a,b)))
    check(all(minimum>=-128*Q and maximum<=128*Q for minimum,maximum in
               ((int(x.min()),int(x.max())) for x in dense[:2])),"score premise")
    check(all(int(x.min())>=0 and int(x.max())<=Q for x in dense[2:]),"loss premise")
    def endpoint(x):
        return np.ascontiguousarray(np.stack((x[...,0]-x[...,2],x[...,2]-x[...,1]),axis=-1))
    return (*dense,delta,np.ascontiguousarray(dense[0].swapaxes(1,2)),
            np.ascontiguousarray(dense[1].swapaxes(0,3)),endpoint(a),endpoint(b))


def oracle(t,h,q):
    k,v=t.k,t.v
    a,b,C,E,d=t.parts[:5]
    item={}
    group=[None]*v
    positive=[True]*v
    # Minimize the local score over each rival first. Separately evaluate the
    # actual common-rival support. The gate can be conservative.
    for prefix in product(range(v),repeat=k-1):
        x=prefix+(q,)
        m=max(x)
        values=[]
        for i,s in enumerate(x):
            if (i,s,m) not in item:
                costs=[]
                for j in range(v):
                    if j==m:
                        continue
                    u=int(a[q,m,j])-int(C[q,m,j])
                    left=min(int(z)*u for z in d[i])//Q
                    ax=left+int(b[m,i,s,j])-int(E[m,i,s,j])
                    costs.append(min(int(z)*ax for z in h[m,i,s])//Q)
                item[i,s,m]=costs
            values.append(item[i,s,m])
        minimum=sum(map(min,values))
        same=min(map(sum,zip(*values,strict=True)))
        check(minimum<=same,"interchanging the minimum and the sum")
        group[m]=minimum if group[m] is None else min(group[m],minimum)
        positive[m] &= same>=16
    return (sum(1<<m for m in range(q,v) if group[m]>=16),
            sum(1<<m for m in range(q,v) if positive[m]))


def compare(pair,obs,q,h,buf,expected,totals):
    plain,gated=pair
    k,v=gated.t.k,gated.t.v
    outs=np.empty(2,np.uint64)
    check(len(buf)==9,"missing endpoint tables")
    pointers=addresses(buf)
    for model in pair:
        model.t.parts=buf
        model.t.ptrs=pointers
    check(obs.gate_masks(k,v,q,pointers,h,outs)==0,"mask interface")
    gate,same=expected if expected is not None else oracle(gated.t,h,q)
    check(int(outs[0])==int(outs[1])==gate and not gate&~same,("gate",k,v,q,gate,same,outs))
    one,p=e.propose_one(plain,q,h)
    two,g=e.propose_one(gated,q,h)
    check(one.tobytes()==two.tobytes() and np.array_equal(p[:5],g[:5]), "changed serialized rows")
    area=sum((m+1)**(k-1)-(m**(k-1) if m>q else 0) for m in range(q,v) if gate>>m&1)
    check((int(g[9]),int(g[10]))==(area,gate.bit_count()),"root area")
    a=e.replay_one(plain,q,h,two)
    b=e.replay_one(gated,q,h,one)
    check(np.array_equal(a,b),"verifier cross-replay")
    totals["queries"]+=1
    totals["roots"]+=v-q
    totals["approved_roots"]+=gate.bit_count()
    totals["conservative_roots"]+=(same^gate).bit_count()
    totals["input_multiplicity"]+=v**(k-1)
    totals["identical_rows"]+=len(one)


def tuple_models(plain,gated,k,v):
    return [SimpleNamespace(lib=u,t=SimpleNamespace(k=k,v=v)) for u in (plain,gated)]


def blank(k,v):
    return (np.zeros((v,v,3),np.int64),np.zeros((k,v,v,3),np.int64),
            np.full((k,2),Q,np.int64),np.full((v,k,v,2),Q,np.int64))


def ternary(plain,gated,obs):
    k,v=3,3
    totals=Counter()
    pair=tuple_models(plain,gated,k,v)
    a,b,d,h=blank(k,v)
    # Every one of the seven reachable slots independently either favors one
    # of three classes by 8 ticks or offers a three-way tie.
    potential=[(0,0,0),(8,0,0),(0,8,0),(0,0,8)]
    row=np.asarray(potential,np.int64)
    for q in range(3):
        states=[(m,(i,3+j,6)) for i,j in product(range(3),repeat=2) for m in [max(i,j,q)]]
        for choices in product(range(4),repeat=7):
            t=row[list(choices)]
            b[:2,:,:,0]=t[:6].reshape(2,v,v)
            b[-1,q,:,0]=t[-1]
            b[...,1]=-b[...,0]
            weak,strong=7^((1<<q)-1),7^((1<<q)-1)
            for m,slots in states:
                best=sum(1 if choices[s]==m+1 else 0 if choices[s]==0 else -1 for s in slots)
                if best<2:
                    weak &= ~(1<<m)
                count=[0]*4
                for s in slots:
                    count[choices[s]]+=1
                if min(count[m+1]-count[j+1] for j in range(3) if j!=m)<2:
                    strong &= ~(1<<m)
            compare(pair,obs,q,h,parts(a,b,d),(weak,strong),totals)
    return dict(totals)


def samples(plain,gated,obs):
    rng=np.random.Generator(np.random.PCG64(6111))
    counter=Counter()
    for k,v in product((3,4,5),(2,3,4,6)):
        pair=tuple_models(plain,gated,k,v)
        for rep in range(6):
            a,b,d,h=blank(k,v)
            if rep==0:
                a[...,0]=np.arange(v)*32
                a[...,1]=-a[...,0]
                if v>=3:
                    a[:,-1,0]=a[:,-2,0]
                    a[:,-1,1]=a[:,-2,1]
            if rep:
                bound=40 if rep<5 else 32*Q
                for matrix in (a,b):
                    matrix[...,0]=rng.integers(-bound,bound+1,matrix.shape[:-1],dtype=np.int64)
                    matrix[...,1]=-matrix[...,0]-rng.integers(0,2,matrix.shape[:-1])
                    matrix[...,2]=rng.integers(0,6,matrix.shape[:-1])
                d[:]=np.sort(rng.integers(0,2*Q+1,d.shape,dtype=np.int64),axis=-1)
                h[:]=np.sort(rng.integers(0,Q+1,h.shape,dtype=np.int64),axis=-1)
            data=parts(a,b,d)
            for q in range(v):
                compare(pair,obs,q,h,data,None,counter)
    for k in (3,4,5):
        v=64
        pair=tuple_models(plain,gated,k,v)
        for tie in (True,False):
            a,b,d,h=blank(k,v)
            a[...,0]=np.arange(v)*32
            if tie:
                a[:,-1,0]=a[:,-2,0]
            a[...,1]=-a[...,0]
            data=parts(a,b,d)
            for q in (0,31,63):
                best=0 if tie else 1<<63
                compare(pair,obs,q,h,data,(best,best),counter)
                counter["v64_cases"]+=1
    # The local minimum genuinely loses information about a common rival.
    a,b,d,h=blank(3,3)
    b[0,:,0,0]=-16
    b[1,:,1,0]=-16
    b[...,1]=-b[...,0]
    t=parts(a,b,d)
    pair=tuple_models(plain,gated,3,3)
    compare(pair,obs,2,h,t,(0,4),counter)
    return dict(counter)


def packets(plain,gated):
    totals=Counter()
    for k,v in product((3,4,5),(3,4)):
        a,b,d,h=blank(k,v)
        a[1:,:,0]=np.arange(v)*Q
        a[1:,:,1]=-a[1:,:,0]
        buf=parts(a,b,d)
        models=[]
        data=[]
        for lib in (plain,gated):
            t=small(lib,k,v,"tie")
            t.t.parts=buf
            t.t.ptrs=addresses(buf)
            t.residual[0,:]=0
            t.raw["U"][0,:]=np.arange(v)
            claims,stats=packet.producer(t)
            meta=packet.meta(t,"operator-fixture")
            data.append(packet.encode(meta,claims))
            models.append(t)
            check(stats["proved"]>0 and stats["ties"]>0 and stats["refuted"]>0,"missing case")
        # Generated raw bytes include header, claims, and priorities.
        check(data[0]==data[1],"different raw certificate bytes")
        alter,truth,ids=custom(models[0])
        for t in models:
            proof=packet.decode(data[0],packet.meta(t,"operator-fixture"))
            result=packet.replay(t,proof)
            check(packet.materialize(t,proof,result).tolist()==ids,"wrong decoded set")
        validate(models[0],meta,alter,truth,ids)
        validate(models[1],meta,alter,truth,ids)
        totals["redundant_terminal_accepted"]+=1
        # Last query has only the all-positive root. Bad witnesses on it must
        # be checked, even when no exception would normally be emitted.
        corrupt=[(x.copy(),y.copy()) for x,y in alter]
        claims,labels=corrupt[-1]
        claims[0,0]=np.uint64(int(claims[0,0])+(1<<32))
        claims[0,3]=0
        corrupt[-1]=(claims,labels[1:])
        rejected(models[1],meta,corrupt,"reverse on a positive root")
        totals["invalid_reverse_rejected"]+=1
        totals["identical_whole_packets"]+=1
        totals["packet_atoms"]+=v**k
        totals["bytes"]+=len(data[0])
    return dict(totals)


def stress_boundary(gated):
    k,v=4,17
    a,b,d,h=blank(k,v)
    a[1:,:,0]=np.arange(v)*Q
    a[1:,:,1]=-a[1:,:,0]
    buf=parts(a,b,d)
    t=small(gated,k,v,"tie")
    t.t.parts=buf
    t.t.ptrs=addresses(buf)
    t.residual[0,:]=0
    t.raw["U"][0,:]=np.arange(v)
    standard,_=packet.producer(t)
    header=packet.meta(t,"operator-fixture")
    baseline=packet.replay(t,standard)
    target=packet.materialize(t,standard,baseline)
    leaves=[]
    for prefix in product(range(v),repeat=k-1):
        x=prefix+(0,)
        m=max(x)
        key,i,j=leaf_key(x)
        leaves.append((key,1<<i,1<<j,((1<<v)-1)^(1<<m),1 if m else 2))
    leaves.sort()
    alternate=list(standard)
    alternate[0]=(np.array([row[:4] for row in leaves],np.uint64),
                  np.array([row[4] for row in leaves],np.int16))
    replay=packet.replay(t,packet.decode(packet.encode(header,alternate),header))
    check(np.array_equal(target,packet.materialize(t,alternate,replay)),"chunked labels")
    for pos in (4095,4096,len(leaves)-1):
        bad=list(alternate)
        values=alternate[0][1].copy()
        values[pos]=0
        bad[0]=(alternate[0][0],values)
        rejected(t,header,bad,"label near chunk boundary")
    return dict(domain=v**k,terminal_count=len(leaves),bad_positions=3)


def run(plain,gated):
    check(plain.columns and not plain.gate and gated.gate and plain.cached and gated.cached,"config")
    with extra_masks() as masks:
        return dict(ternary=ternary(plain,gated,masks),samples=samples(plain,gated,masks),
                    packets=packets(plain,gated),boundary=stress_boundary(gated))


if __name__=="__main__":
    with e.build(columns=True,parallel=True) as plain:
        with e.build(columns=True,parallel=True,gate=True) as gated:
            print(run(plain,gated))
