"""Discharge an exceptional rectangle by bounded final-prefix comparisons."""
from collections import Counter
from functools import lru_cache
import numpy as np
from ..numerics import terminal
from ..pipeline import require
from ...phase3c import arithmetic as fp
from ...phase3c.checker import decode
from ...phase3d2.rebuild import _payload


def bits(word):
    while word:
        one=word&-word
        yield one.bit_length()-1
        word-=one


def shape(key,k,q):
    # The C++ checker constructs the slice independently. Untrusted row
    # data is never decoded here before that native check has succeeded.
    root,u=divmod(key,4096)
    m,f=divmod(root,5)
    coords=[i for i in range(k-1) if i!=f or k==3][-2:]
    others=[i for i in range(k-1) if i not in coords]
    points=divmod(u,64)
    fixed=[0]*k
    fixed[-1]=1<<q
    for i,x in zip(others,points):fixed[i]=1<<x
    return m,coords,fixed


def axes(row,k,q):
    key,X,Y,_=row
    m,(a,b),fixed=shape(key&0xffffffff,k,q)
    fixed[a]=X
    fixed[b]=Y
    return [list(bits(x)) for x in fixed]


class ExactBox:
    def __init__(self,model):
        self.m=model
        k,v,d=model.t.k,model.t.v,model.t.d
        self.h=np.empty((k,v,2),np.uint32)
        self.hf=self.h.view(np.float32)
        self.out=np.empty((v,4),np.float32)
        self.int_out=self.out.view(np.uint32)
        self.counters=Counter()
        self.exp=lru_cache(maxsize=65536)(lambda gap:_payload(fp.exp_neg(fp.rn(gap))))

    def clear(self):
        self.exp.cache_clear()

    def decide(self,q,row,checking=False):
        key,X,Y,pending=row
        src=self.m
        k,v,d=src.t.k,src.t.v,src.t.d
        target,(a,b),masks=shape(key,k,q)
        masks[a]=X;masks[b]=Y
        slots=[list(bits(n)) for n in masks]
        intervals=src.front[1][q]
        scores=[[s[t] for t in col] for s,col in zip(intervals,slots,strict=True)]
        low=max(map(min,scores))
        high=max(map(max,scores))
        for i,(codes,vals) in enumerate(zip(slots,scores,strict=True)):
            for t,s in zip(codes,vals,strict=True):
                self.h[i,t,0]=self.exp(s-high)
                self.h[i,t,1]=self.exp(min(0,s-low))
        status=src.lib.raw_last(k,v,d,q,pending|(1<<target),np.array(masks,np.uint64),
                        self.hf,src.residual,src.values,src.raw["O"],src.raw["U"],self.out)
        require(status==0,f"invalid prefix range {status}")
        self.counters["box_calls"]+=1
        self.counters["directions"]+=pending.bit_count()
        self.counters["box_single"]+=int(X.bit_count()*Y.bit_count()==1)
        def raw(j):
            a,b,c,e=self.int_out[j].tolist()
            p=decode(a)+decode(b)
            r=decode(c)+decode(e)
            require(-fp.MAX<=p<=r<=fp.MAX,"unsafe prefix")
            return p,r
        lo,hi=raw(target)
        if checking:
            # Independent endpoint evaluation on listed columns only.
            weak=True
            tied=None
            strict=True
            ml,mh=fp.rn(lo),fp.rn(hi)
            for j in bits(pending):
                l,r=raw(j)
                bot,top=fp.rn(l),fp.rn(r)
                if bot>mh:return -1-j
                if top>ml:weak=False
                if top>=ml:strict=False
                if ml==mh==bot==top and tied is None:tied=1+j
            if strict:return 0
            return tied if weak else None
        tie=None
        weak=strong=True
        for j in bits(pending):
            l,r=raw(j)
            upper=terminal.compare(hi,l)
            if upper<0:return -1-j
            lower=terminal.compare(lo,r)
            if lower<0:weak=False
            if lower<=0:strong=False
            if lower==upper==0 and tie is None:tie=1+j
        if strong:return 0
        return tie if weak else None

    def separate(self,q,row):
        decision=self.decide(q,row)
        if decision is not None:
            yield row,decision
            return
        axis=1 if row[1].bit_count()>=row[2].bit_count() else 2
        options=list(bits(row[axis]))
        cut=len(options)//2
        require(cut>0,"undecided singleton")
        self.counters["box_splits"]+=1
        for group in (options[:cut],options[cut:]):
            piece=list(row)
            piece[axis]=sum(1<<x for x in group)
            yield from self.separate(q,piece)
