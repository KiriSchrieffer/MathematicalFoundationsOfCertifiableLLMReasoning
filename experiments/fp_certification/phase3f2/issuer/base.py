"""Generate without a label source or historical proposals, from the supplied weight arrays."""
from contextlib import contextmanager
from math import comb
from collections import Counter
from itertools import chain
import base64,zlib
from .emit import stream,ensure
from ...phase3f.pilot import base as impl
from ...phase3f.pilot.all_budgets import engine
from ...phase3f.pilot.base import choice,sc,np
from ..rankcheck.rules import MAX_OPEN_ROOTS


@contextmanager
def tools():
    with impl.build() as lib,engine() as scores:yield lib,scores


def bits(z):
    p=[]
    while z:
        a=z&-z
        p.append(a.bit_length())
        z-=a
    return p


def coefficients(lib,model):
    # General exact projections handle simple small controls where the fast
    # packing would be unnecessary.
    t=sc.prepare(lib,model.weights,python=model.v<64)
    return t


def block_record(buf,q,m,n,occ,orders,positions,rows,steps):
    buf.extend([q,m,n,occ])
    if n==0:
        buf.append(positions)
        return
    width=(m+7)//8
    for order in orders:buf.extend(order)
    for z in chain(positions,rows):buf.extend(z.to_bytes(width,"little"))
    buf.append(len(steps))
    width=(m**n).bit_length()
    span=(width+7)//8
    for b,l,u in steps:
        buf.append(b)
        buf.extend(l.to_bytes(span,"little"))
        buf.extend(u.to_bytes(span,"little"))


def upper(rows):
    m=len(rows)
    B={i for i in range(m) if (rows[i]>>i)&1}
    ds=sorted(len(B)-r.bit_count() for i,r in enumerate(rows) if i not in B)
    return sum(1<<(i+t) for i,t in enumerate(ds)),len(B),sum(len(B)-x for x in ds)


def peaks(t,q):
    s=t.scores[q]
    c=int(s[-1,q])
    raw=bytearray()
    for m in range(t.v):
        c=max(c,int(max(s[:-1,m])))
        if m>=q:
            raw+=(c<<(149-t.p)).to_bytes(24,"little",signed=True)
    return raw


class Proposal:
    def __init__(self,network,settings,soft=False):
        self.net=network
        self.lib,self.solver=settings
        self.t=coefficients(self.lib,network)
        self.soft=soft
        self.summary=[0]*11
        self.pending=[]
        self.masses=Counter()
        self.domain=0
        self.limits=[0]*(network.v-1)

    def query(self,q):
        t,lib=self.t,self.lib
        k,v=t.k,t.v
        z=sc.enclosure(lib,t,q)
        candidate,_=choice.choose(lib,t,q,z)
        signs=np.zeros((v,k,v+1,2),np.uint64)
        ensure(lib.negative_row(k,v,q,t.ptrs,z,signs,0)==0,"reverse bound")
        buf=peaks(t,q)
        updates=0
        counts=self.summary
        for m in range(q,v):
            power=1
            for n in range(k if m==q and m else k-1 if m else 1):
                if n:power*=m
                start=len(buf)
                mult=comb(k-1,n)
                self.domain+=power*mult
                occ=int(signs[m,n,v,0])
                counts[0]+=1
                counts[1]+=int(n==0)
                counts[2]+=3*m
                counts[4]+=occ
                if n==0:
                    # No rank positions are present in a singleton.
                    counts[2]-=3*m
                    on=int(candidate[m,n,0,2])
                    counts[3]+=on
                    block_record(buf,q,m,n,occ,[],on,[],[])
                    lo,hi=(on,),(1-occ,)
                else:
                    sl=candidate[m,n,:m]
                    orders=(sl[:,3].tolist(),sl[:,5].tolist())
                    positive=[int.from_bytes(np.packbits(sl[:,a].astype(np.uint8),
                                            bitorder="little").tobytes(),"little") for a in (2,4,6)]
                    rows=[i+(j<<64) for i,j in signs[m,n,:m].tolist()]
                    if self.soft:
                        # A separately permitted underclaim. Keep one candidate,
                        # exchange the two named orders, withhold reverse labels.
                        orders=(orders[1],orders[0])
                        positive=[positive[0],0,0]
                        rows=[0]*m
                        counts[4]-=occ
                        occ=0
                    cap,pure,mixed=upper(rows) if occ else ((1<<m)-1,0,0)
                    counts[3]+=sum(x.bit_count() for x in positive)
                    counts[5]+=pure
                    counts[6]+=mixed
                    if cap==(1<<m)-1:hi=(power,)*m
                    else:hi=self.solver(m,n,bits(cap))
                    if occ:hi=(0,)+hi[1:]
                    if cap in positive and not (occ and cap==(1<<m)-1):lo=hi
                    else:lo=tuple(max(vals) for vals in zip(*(self.solver(m,n,bits(p))
                                                      for p in positive),strict=True))
                    step=[]
                    last=None
                    for j,pair in enumerate(zip(lo,hi,strict=True)):
                        if pair!=last:step.append((j,*pair))
                        last=pair
                    counts[7]+=len(step)
                    block_record(buf,q,m,n,occ,orders,positive,rows,step)
                updates+=1
                delta=[b-a for a,b in zip(lo,hi,strict=True)]
                ensure(len(buf)>start and min(delta)>=0,"profile")
                if max(delta)>0:
                    counts[8]+=1
                    counts[9]+=power*mult
                    counts[10]+=max(delta)*mult
                    if len(self.pending)<MAX_OPEN_ROOTS:self.pending.append(((q,m,n),lo,hi,mult))
                self.masses[lo,hi]+=mult
        packed=base64.b64encode(zlib.compress(buf,level=4)).decode("ascii")
        return ["Q",q,updates,len(buf),packed]

    def run(self,path):
        v=self.net.v
        lo=self.limits.copy()
        hi=self.limits.copy()
        with stream(path) as writer:
            writer.row(self.net.head)
            for q in range(v):writer.row(self.query(q))
            ensure(self.domain==v**self.net.k,"domain")
            for (L,U),mass in self.masses.items():
                for a,x in ((lo,L),(hi,U)):
                    for b in range(v-1):a[b]+=mass*x[min(b,len(x)-1)]
            writer.row(["SUM",*self.summary,lo,hi])
            self.sha=writer.seal()
            self.size=writer.size
        self.lower=lo
        self.upper=hi
        return self
