"""Independent exact and projected re-evaluation of the precommitted candidates.

The only input tuples traversed are the 18 small pre-F4 obligations in the
closed 4-64 archive. No F0 data are needed. The proof generator, directional
optimizer and 3C coefficient kernel are not imported.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product,combinations
from functools import lru_cache
from pathlib import Path
import argparse
import json
import gc

from .common import I,HERE,Record,sha,mem,output,need
from .... import preflight as ref

Q=1<<44
UNIT=1<<3072
u=F(1,1<<24)
A=1+u
eta=F(1,1<<150)
tau=32*A**31*eta
gd=A**32-1
kap=A**38-1


def raw(y):
    q,r=divmod(y.numerator*UNIT,y.denominator)
    need(not r,"insufficient common dyadic scale")
    return q


def down(y):
    return (y.numerator*Q)//y.denominator


def up(y):
    return -down(-y)


def lower(v,p):
    return min(v*p[0],v*p[1])//Q


def upper(v,p):
    return -lower(-v,p)


def tokens(group):
    q,m,n,S,outside,cut,pattern=group
    S=set(S)
    allowed=range(m) if outside else sorted(S)
    for low in combinations(range(3),n):
        if pattern>=0 and sum(1<<k for k in low)!=pattern:
            continue
        for x in product(allowed,repeat=n):
            if cut>=0 and max(x,default=-1)!=cut:
                continue
            if any(t not in S for t in x)!=bool(outside):
                continue
            row=[m,m,m,q]
            for k,t in zip(low,x,strict=True):
                row[k]=t
            need(max(row)==m,"target")
            yield tuple(row)


def inner(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


class Direct:
    def __init__(self,w):
        self.w=w
        self.embedding=[[ref.add(e,p) for e in w["E"]] for p in w["P"]]
        self.v=[[ref.linear(e,w["V"]) for e in row] for row in self.embedding]
        self.O=list(zip(*w["O"]))
        self.U=list(zip(*w["U"]))
        self.zeta=[]
        for c in range(32):
            H=sum(max(abs(item[c]) for item in block) for block in self.v)
            self.zeta.append(A**4*eta*H/I+4*A**3*eta)
        self.offset=[A*(A**32*inner(self.zeta,map(abs,col))/I+tau) for col in self.O]
        self.fixed=lru_cache(None)(self._fixed)
        self.value=lru_cache(None)(self._value)
        self.edge=lru_cache(None)(self._edge)
        self.score=lru_cache(None)(self._score)
        self.query=lru_cache(None)(lambda q:ref.linear(self.embedding[-1][q],w["Q"]))

    def _score(self,q,i,t):
        k=ref.linear(self.embedding[i][t],self.w["K"])
        return ref.rn(ref.dot(self.query(q),k)*I,ref.sqrt_int(32))

    def _fixed(self,q,m):
        r=self.embedding[-1][q]
        direct=[]
        for j in range(64):
            if j==m:
                continue
            delta=[a-b for a,b in zip(self.U[m],self.U[j])]
            mass=[abs(a)+abs(b) for a,b in zip(self.U[m],self.U[j])]
            abs_delta=list(map(abs,delta))
            a=F(inner(r,delta),I**2)
            one=(u*inner(map(abs,r),abs_delta)+A*gd*inner(map(abs,r),mass))/I**2
            two=(inner(self.offset,abs_delta)+gd*inner(self.offset,mass))/I
            c=one+two+2*tau
            direct.append((j,delta,abs_delta,mass,a,c))
        return direct

    def _value(self,q,m,i,t):
        v=self.v[i][t]
        sv=[inner(v,col) for col in self.O]
        av=[inner(map(abs,v),map(abs,col)) for col in self.O]
        values=[]
        for j,delta,ab,mu,a,c in self.fixed(q,m):
            b=F(inner(sv,delta),I**3)
            E=(kap*inner(av,ab)+gd*(1+kap)*inner(av,mu))/I**3
            values.append((j,a,b,c,E))
        return values

    def _edge(self,q,m,M,i,t):
        h=F(ref.exp_negative(ref.rn(self.score(q,i,t)-M)),I)
        endpoints=((1-u)**(4-max(i,1)),A**(4-max(i,1)))
        hi,pi=(down(h),up(h)),(down(endpoints[0]),up(endpoints[1]))
        vertices=[]
        for j,a,b,c,e in self.value(q,m,i,t):
            g=raw(min(h*(a*r+b) for r in endpoints))
            er=raw(max(h*(c*r+e) for r in endpoints))
            f=raw(min(h*((a-c)*r+b-e) for r in endpoints))
            aa,bb,cc,ee=down(a),down(b),up(c),up(e)
            sg=lower(lower(aa,pi)+bb,hi)
            se=upper(upper(cc,pi)+ee,hi)
            sf=lower(lower(aa-cc,pi)+bb-ee,hi)
            need(sg*UNIT<=g*Q and se*UNIT>=er*Q and sf*UNIT<=f*Q and
                 sf>=sg-se and f>=g-er,"edge direction")
            vertices.append((j,g,er,f,sg,se,sf))
        return vertices


class Aggregate:
    def __init__(self):
        self.g=None
        self.e=None
        self.dg=None
        self.de=None
        self.z=None
        self.live=None
        self.shared=None
        self.sg=self.se=self.sf=None

    def add(self,g,e,f,sg,se,sf):
        z=f-g+e
        if self.g is None or g<self.g[0]:
            self.dg=self.g[0] if self.g is not None else None
            self.g=(g,-e,z)
        elif g==self.g[0]:
            self.g=min(self.g,(g,-e,z))
        elif self.dg is None or g<self.dg:
            self.dg=g
        if self.e is None or -e<self.e[0]:
            self.de=-self.e[0] if self.e is not None else None
            self.e=(-e,g,z)
        elif -e==self.e[0]:
            self.e=min(self.e,(-e,g,z))
        elif self.de is None or e>self.de:
            self.de=e
        self.z=min(self.z,z) if self.z is not None else z
        self.live=min(self.live,f) if self.live is not None else f
        self.shared=min(self.shared,g-e) if self.shared is not None else g-e
        self.sg=min(self.sg,sg) if self.sg is not None else sg
        self.se=max(self.se,se) if self.se is not None else se
        self.sf=min(self.sf,sf) if self.sf is not None else sf

    def bounds(self):
        g,neg_e,zz=self.g
        minus_e,cost,ze=self.e
        low=g+minus_e
        x=-minus_e+neg_e
        y=cost-g
        below=min(x,y)
        if self.dg is not None and self.de is not None:
            below=min(below,self.dg-g-minus_e-self.de)
        a=low+below+self.z
        b=low+min(x+zz,y+ze)
        need(low<=self.shared<=self.live and low<=a<=self.live<=b,"candidate interval")
        return (low,a,b,self.shared,self.live,self.sg-self.se,self.sf,self.sg)


def certify(g,item):
    q,m=item["group"][:2]
    store={}
    inputs=set()
    for x in tokens(item["group"]):
        need(x not in inputs,"duplicate candidate")
        inputs.add(x)
        M=max(g.score(q,i,t) for i,t in enumerate(x))
        if M not in store:
            store[M]=[Aggregate() for _ in range(63)]
        edges=[g.edge(q,m,M,i,t) for i,t in enumerate(x)]
        for rec,u0,u1,u2,u3 in zip(store[M],*edges,strict=True):
            need(u0[0]==u1[0]==u2[0]==u3[0],"rival alignment")
            rec.add(*(u0[i]+u1[i]+u2[i]+u3[i] for i in range(1,7)))
    need(len(inputs)==item["size"] and len(store)==item["M_count"],"branch population")
    all_bounds=[v.bounds() for records in store.values() for v in records]
    low,a,b,shared,live,sg,sf,sig=map(min,zip(*all_bounds))
    need((sg,sf)==(item["F3"],item["F4"]) and sg<16<=sig,"candidate mechanism")
    need([(value<<80)//UNIT for value in (low,a,b)]==item["interval80"],"pre-F4 lower/upper")
    need(0<=live*Q-sf*UNIT<=2112*UNIT and 0<=low*Q-sg*UNIT<=2112*UNIT,"projection")
    need(b*Q<16*UNIT and live<=0,"unresolved forecast")
    return dict(seed=item["seed"],part=item["label"],position=item["index"],inputs=len(inputs),
        branches=len(store),F3=sg,F4=sf,pure_signal=sig,
        real80=dict(F3=(low<<80)//UNIT,token=(shared<<80)//UNIT,F4=(live<<80)//UNIT,
                    prediction_low=(a<<80)//UNIT,prediction_high=(b<<80)//UNIT),
        point=a==b,strict_token=shared>low,strict_factor=live>shared,
        exact_directions=len(all_bounds),paths_times_directions=len(inputs)*63)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    batch=json.loads((HERE/"panel.json").read_bytes())["models"]
    rows=[]
    for model in batch:
        if not model["forecast"]["candidates"]:
            continue
        seed=model["panel"]
        direct=Direct(Record(seed).weights())
        rows.extend(certify(direct,ev) for ev in model["forecast"]["candidates"])
        del direct
        gc.collect()
        print(seed,len(rows),mem(),flush=True)
    fields=("point","strict_token","strict_factor","inputs","branches","paths_times_directions","exact_directions")
    counts={k:sum(r[k] for r in rows) for k in fields}
    counts.update(groups=len(rows),models=len({r["seed"] for r in rows}))
    sources={p.name:sha(p.read_bytes()) for p in (Path(__file__),HERE/"panel.json",HERE/"common.py",Path(ref.__file__))}
    output("precheck.json",dict(counts=counts,reviewed=sources,checked=rows),args.write)
    print(counts)


if __name__=="__main__":
    main()
