"""Streaming T1 check. The producer's optimization and code paths are not used."""
from .io import Reader,need,require,matches,payload,vector,uint
from .rules import MAX_OPEN_ROOTS,MAX_WORK,MAX_STEPS,INFLATE_LIMIT
from .scans import peak_bytes,tiny
from .native import Model
from .logic import losses,atoms,dominates
from math import comb
from functools import lru_cache
from collections import Counter
import numpy as np


class Cursor:
    __slots__=("raw","at")
    def __init__(self,raw):self.raw,self.at=raw,0
    def take(self,n):
        f=self.at+n
        need(n>=0 and f<=len(self.raw),"short root record")
        data=self.raw[self.at:f]
        self.at=f
        return data
    def word(self,n):return int.from_bytes(self.take(n),"little")
    def byte(self):return self.word(1)


def parse(model,q,frame,f):
    _,idx,declared,length,block=vector(frame,5)
    k,v=model.k,model.v
    need(idx==q,"query order")
    expected=1+(v-q-1)*(k-1)+(k-1 if q>0 else 0)
    need(declared==expected and uint(length,INFLATE_LIMIT)>0,"query extent")
    raw=payload(block,length)
    need(len(raw)==length,"inflated length")
    cur=Cursor(raw)
    need(cur.take((v-q)*24)==peak_bytes(f),"root score maximum")
    proposed=np.zeros((v,k,v,7),dtype=np.int16)
    items=[]
    for m in range(q,v):
        width=(m+7)//8
        for n in range(k-int(m!=q) if m else 1):
            need(cur.take(3)==bytes([q,m,n]),"root order or occupancy")
            flag=cur.byte()
            need(flag<2,"unknown obstruction flag")
            if not n:
                accepted=cur.byte()
                need(accepted+flag<=1,"singleton truth conflict")
                proposed[m,0,0,2::2]=accepted
                items.append((m,n,flag,accepted,(),()))
                continue
            row=proposed[m,n,:m]
            for j in (3,5):
                perm=cur.take(m)
                need(sorted(perm)==list(range(m)),"invalid permutation")
                row[:,j]=np.frombuffer(perm,np.uint8)
            bs=cur.take(width*3)
            pos=tuple(int.from_bytes(bs[t*width:(t+1)*width],"little") for t in range(3))
            need(all(p>>m==0 for p in pos),"nonzero padding")
            row[:,2::2]=np.unpackbits(np.frombuffer(bs,np.uint8).reshape(3,width),axis=1,
                                     bitorder="little")[:,:m].T
            mat=cur.take(width*m)
            count=cur.byte()
            need(1<=count<=m,"invalid step count")
            L=max(1,((m**n).bit_length()+7)//8)
            step=cur.take(count*(2*L+1))
            items.append((m,n,flag,pos,mat,step))
    need(cur.at==len(raw) and len(items)==expected,"surplus or missing root data")
    return proposed,items


def reverse(mask,m,n,marked,bytestr,v):
    need(not marked or mask[m,n,v,0]==1,"unproved negative root")
    if not n:return 0,0,0
    if not marked:
        need(not any(bytestr),"unmarked negative type")
        return (1<<m)-1,0,0
    width=(m+7)//8
    certified=mask[m,n,:m].tolist()
    bad=0
    rows=[]
    for i,(x,y) in enumerate(certified):
        bits=int.from_bytes(bytestr[width*i:width*(i+1)],"little")
        need(not bits&~(x+(y<<64)),"unproved strict type")
        if bits>>i&1:
            need(bits==(1<<i),"invalid unary row")
            bad|=1<<i
        else:rows.append(bits)
    need(all(not z&~bad for z in rows) and (n>=2 or not any(rows)),"invalid cross endpoint")
    f=sorted(x.bit_count() for x in rows)
    slots=0
    for j,r in enumerate(f):
        loc=m-1-j-r
        need(0<=loc<m and not (slots>>loc)&1,"infeasible position bound")
        slots|=1<<loc
    return slots,bad.bit_count(),sum(f)


@lru_cache(20000)
def score(m,n,p):
    if p==(1<<m)-1:return (m**n,)*m
    if not p:return (0,)*m
    dead=tuple(z.bit_length() for z in atoms(((1<<m)-1)^p))
    return tuple(m**n-t for t in losses(m,n,dead))


def check_steps(block,m,n,left,right):
    need(len(left)==m and len(right)==m,"profile length")
    L=max(1,((m**n).bit_length()+7)//8)
    stride=1+2*L
    want=0
    prev=(-1,-1)
    for b,(lo,hi) in enumerate(zip(left,right,strict=True)):
        need(prev[0]<=lo<=hi<=m**n and prev[1]<=hi,"invalid budget curve")
        if (lo,hi)==prev:continue
        need(want+stride<=len(block) and block[want]==b,"missing budget breakpoint")
        need(lo==int.from_bytes(block[want+1:want+L+1],"little") and
             hi==int.from_bytes(block[want+L+1:want+stride],"little"),"budget value mismatch")
        want+=stride
        prev=lo,hi
    need(want==len(block),"redundant cut or surplus interval")
    return want//stride


class Bound:
    def __init__(self,w):
        self.w=w
        self.cost=Counter()
        self.gap=0
        self.domain=0
        self.open=[]
        self.lo=[0]*(w.v-1)
        self.hi=[0]*(w.v-1)
        self.debt=0
        self.work=0

    def row(self,q,m,n,flag,claim,mat,block,negative):
        k,v=self.w.k,self.w.v
        self.cost["roots"]+=1
        self.cost["occupied"]+=flag
        slots,pure,pairs=reverse(negative,m,n,flag,mat,v)
        D=comb(k-1,n)
        vol=m**n
        self.domain+=D*vol
        if n==0:
            left=(claim,)
            right=(1-flag,)
            self.cost["n0"]+=1
            self.cost["positive"]+=claim
        else:
            self.cost["rank_flags"]+=3*m
            self.cost["positive"]+=sum(z.bit_count() for z in claim)
            self.cost["unary"]+=pure
            self.cost["mixed"]+=pairs
            full=(1<<m)-1
            if slots!=full:
                need(all(dominates(slots,t) for t in set(claim)),"position dominance violated")
            # Deterministic conservative work guard, independent of cache state.
            for word in {slots} if slots in claim else {slots,*claim}:
                dead=full^word
                runs=(dead & ~(dead<<1)).bit_count()
                self.work+=m+4*(runs+1)**3
            require(self.work<=MAX_WORK,"rank interval work ceiling")
            right=score(m,n,slots)
            if slots in claim:
                need(not flag or slots!=((1<<m)-1),"negative and whole proof")
                left=right
            else:
                left=tuple(map(max,*(score(m,n,z) for z in set(claim)))) if len(set(claim))>1 else score(m,n,claim[0])
                if flag:right=(0,)+right[1:]
            self.cost["breakpoints"]+=check_steps(block,m,n,left,right)
            require(self.cost["breakpoints"]<=MAX_STEPS,"breakpoint ceiling")
        delta=max(x-y for x,y in zip(right,left,strict=True))
        need(delta>=0,"negative gap")
        if delta:
            self.cost["residuals"]+=1
            self.debt+=vol*D
            if len(self.open)<MAX_OPEN_ROOTS:
                self.open.append(((q,m,n),left,right,D))
            self.gap+=D*delta
        return left,right,D

    def summary(self):
        return ["SUM",*[self.cost[z] for z in ("roots","n0","rank_flags","positive","occupied",
                 "unary","mixed","breakpoints","residuals")],self.debt,self.gap,self.lo,self.hi]


def check_base(w,packet,rt,visitor=None):
    b=Bound(w)
    with Reader(packet) as src:
        matches(src.next("B",1024),w.header,"arithmetic or weight binding")
        model=Model(w,rt)
        # Delay multiplying and adding equal curves to reduce repeated work.
        totals=Counter()
        for q in range(w.v):
            f=model.front(q)
            proof,rows=parse(model,q,src.next("Q"),f)
            out=model.verify(q,f,proof) if model.full else tiny(model,f,q,proof)
            for raw in rows:
                m,n=raw[:2]
                lo,hi,D=b.row(q,*raw,out)
                totals[lo,hi]+=D
                if visitor is not None:visitor((q,m,n),lo,hi,D,raw,proof[m,n])
        for (lo,hi),multiple in totals.items():
            for j in range(w.v-1):
                s=min(j,len(lo)-1)
                b.lo[j]+=multiple*lo[s]
                b.hi[j]+=multiple*hi[s]
        need(b.domain==w.domain and b.cost["n0"]==w.v*(w.v+1)//2 and
             0<=max(y-x for x,y in zip(b.lo,b.hi))<=b.gap<=w.domain,"aggregate")
        matches(src.next("SUM",65536),b.summary(),"aggregate claim")
        b.sha=src.finish()
        b.bytes=src.bytes
    return model,b
