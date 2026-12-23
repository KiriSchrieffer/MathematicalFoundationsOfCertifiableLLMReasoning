"""Independent checks for T1b,c, P2 and all-measure closure.

Do not infer a minimum from a successful deletion pass. A positive type
needs every unresolved member. A negative type needs one verified nonpositive.
"""

from collections import Counter
from itertools import product
from .io import Reader,need,require,vector,uint,matches
from .rules import (SCHEMA,MODES,LIMITS,EXTRA_LIMIT,MAX_STATES,MAX_STATE_TOTAL,
                    MAX_OPEN_ROOTS,MAX_WORDS,MAX_POINTS)
from .scans import residual,sign_point
from .logic import Language,Meter,atoms


def implied(h,edges):
    seen=0
    for sub in edges:
        if sub&h==sub:seen|=sub
        if seen==h:return True
    return False


def typekey(h):
    return h.bit_count(),tuple(atoms(h))


def group_cost(m,G,edges,ledger):
    vector(G)
    need(1<=len(G)<=m,"exchange class count")
    labels=set()
    total=1
    for block in G:
        vector(block)
        need(0<len(block)<=m,"empty exchange class")
        total*=len(block)+1
        require(total<=MAX_STATES,"per-solve quotient ceiling")
        anchor=1<<uint(block[0],m-1)
        for token in block:
            uint(token,m-1)
            need(token not in labels,"repeated exchange label")
            labels.add(token)
            other=1<<token
            if anchor==other:continue
            for e in edges:
                if bool(e&anchor)!=bool(e&other):
                    need((e^anchor^other) in edges,"false vertex identification")
    need(len(labels)==m,"missing exchange label")
    ledger["states"]+=total
    require(ledger["states"]<=MAX_STATE_TOTAL,"total quotient ceiling")
    return total


def checked_plan(m,n,word,b,value,obstacles):
    order,z,fee=vector(word,3)
    vector(order,m)
    need(sorted(uint(t,m-1) for t in order)==list(range(m)),"witness is not a permutation")
    uint(z,(1<<m)-1)
    actual=sum(bool((z>>i^z>>(i-1))&1) for i in range(1,m))
    need(uint(fee,b)==actual,"unpaid or fictitious cut")
    score=0
    present=0
    for j,v in enumerate(order,1):
        present|=1<<v
        if z>>(j-1)&1:
            need(not any((1<<v)&t and t&present==t for t in obstacles),"unsafe witness rank")
            score+=j**n-(j-1)**n
    need(score==value,"witness payoff")


class Local:
    def __init__(self,w,key,raw,meter,stats):
        self.w=w
        self.key=key
        self.m=key[1] if key[2] else 1
        self.n=key[2] or 1
        self.J,self.K,self.pending,self.counts,self.fingerprint=raw
        self.weak=set(self.J)
        self.strong=set(self.K)
        self.cache={}
        self.meter=meter
        self.bill=stats
        self.bought={}

    def values(self,edges):
        key=frozenset(edges)
        if key not in self.cache:
            g=Language(self.m,key,self.meter)
            front=g.frontier()
            self.meter.spend(len(front)*self.m**3)
            self.cache[key]=g.values(self.n),front
        return self.cache[key]

    def snapshot(self,snap):
        a,b,lo,hi=vector(snap,4)
        for group,family,target in [(a,self.weak,lo),(b,self.strong,hi)]:
            group_cost(self.m,group,family,self.bill)
            vector(target,self.m)
            matches(target,self.values(family)[0],"incorrect endpoint curve")
        need(all(p<=q for p,q in zip(lo,hi,strict=True)),"bad enclosure")
        return lo,hi

    def query(self,entry,discovery):
        h,observations=vector(entry,2)
        uint(h,(1<<self.m)-1)
        need(h in self.weak-self.strong,"repeated or decided support")
        pool=self.pending[h]
        if discovery:need(h==min(self.weak-self.strong,key=typekey),"query policy")
        vector(observations)
        need(0<len(observations)<=len(pool),"missing or duplicate charges")
        self.bill["points"]+=len(observations)
        require(self.bill["points"]<=MAX_POINTS,"point ceiling")
        seen=set()
        value=True
        for i,line in enumerate(observations):
            seq,j,mark,code=vector(line,4)
            seq=tuple(uint(t,self.w.v-1) for t in vector(seq,self.w.k))
            need(value and seq not in seen and seq in pool,"not a new undecided member")
            if discovery:need(pool[i]==seq,"nonlexicographic point")
            uint(j,self.w.v-1)
            uint(mark,2)
            expected=sign_point(self.w,seq)
            matches(line,expected,"wrong scalar sign, rival or logits")
            value=mark==1
            seen.add(seq)
        if value:
            need(len(seen)==len(pool),"incomplete positive type")
            self.weak.remove(h)
        else:self.strong.add(h)
        self.bought[h]=(value,len(observations))

    def minimum(self,method,answers,mode):
        if mode in ("trace","sufficient"):
            matches(method,[],"unsupported minimum claim")
            return
        cost=sum(count for yes,count in self.bought.values())
        if mode=="all":
            matches(method,["closure"],"all-measure lower bound missing")
            self.meter.spend(len(self.J)*max(1,len(self.strong)))
            need(all(implied(t,self.strong) for t in self.weak-self.strong),"unclosed named support")
            # Once the union closure is fixed, its unique nonempty basis
            # is the same in every completion. Use only witnessed adverse types.
            negative={u for u in self.strong-self.K if not implied(u,self.strong-{u})}
            positive={u for u in self.J-self.strong if not implied(u,self.strong)}
            need(set(self.bought)==negative|positive,"unneeded support in named minimum")
            lower=len(negative)+sum(len(self.pending[t]) for t in positive)
            need(cost==lower,"not the least all-measure point count")
        else:
            if mode=="sym":
                need(self.values(self.weak)[1]==self.values(self.strong)[1],"unequal rank languages")
            if method==["exhaust"]:
                self.no_cheaper(answers,cost)
            else:
                tag,proofs=vector(method,2)
                need(tag=="force","unrecognized minimum rule")
                vector(proofs,len(self.bought))
                for h,proof in zip(sorted(self.bought),proofs,strict=True):
                    declared,b,other,group=vector(proof,4)
                    need(declared==h,"missing sensitivity type")
                    uint(b,self.m-1)
                    good,count=self.bought[h]
                    # Opposite endpoints eliminate any dependency on unseen labels.
                    alt=(self.strong|{h}) if good else (self.weak-{h})
                    group_cost(self.m,group,alt,self.bill)
                    price=self.values(alt)[0][b]
                    need(price==other and (price<answers[b] if good else price>answers[b]),
                         "lower bound not forced over all completions")
                    need(count==(len(self.pending[h]) if good else 1),"redundant charged point")
        self.bill["minimum"]+=cost

    def no_cheaper(self,target,cost):
        uncertain=sorted(self.J-self.K)
        require(len(uncertain)<=7,"exhaustive lower proof size")
        # The alternative proof must be possible in *some* completion of
        # the observed signs. Sufficient lower bound for the actual model.
        for choices in product((0,1,2),repeat=len(uncertain)):
            pos={t for t,z in zip(uncertain,choices) if z==1}
            neg={t for t,z in zip(uncertain,choices) if z==2}
            if neg-self.weak or pos&self.strong:continue
            if len(neg)+sum(len(self.pending[t]) for t in pos)>=cost:continue
            need(self.values(self.J-pos)[0]!=tuple(target) or
                 self.values(self.K|neg)[0]!=tuple(target),"cheaper compatible certificate")

    def verify(self,r,mode):
        tag,q,m,n,counts,fingerprint,steps,snapshots,witnesses,method=vector(r,10)
        need(tag=="R" and (q,m,n)==self.key,"wrong recovery root")
        matches(counts,self.counts,"wrong signed census")
        need(fingerprint==self.fingerprint,"missing undecided inputs")
        vector(steps)
        require(len(steps)<=MAX_POINTS,"point transcript too long")
        discovery=mode=="trace"
        vector(snapshots,len(steps)+1 if discovery else 1)
        if discovery:
            lo,hi=self.snapshot(snapshots[0])
        for i,move in enumerate(steps):
            if discovery:need(lo!=hi,"query after certified stop")
            self.query(move,discovery)
            if discovery:lo,hi=self.snapshot(snapshots[i+1])
        if not discovery:lo,hi=self.snapshot(snapshots[0])
        need(lo==hi,"not equal on all budgets")
        # Include a further solve for backtracking in deterministic accounting.
        group_cost(self.m,snapshots[-1][0],self.weak,self.bill)
        for b,word in enumerate(vector(witnesses,self.m)):
            checked_plan(self.m,self.n,word,b,lo[b],self.weak)
        self.minimum(method,lo,mode)
        self.bill["roots"]+=1
        self.bill["types"]+=len(steps)
        self.bill["remaining"]+=len(self.weak-self.strong)
        self.bill["witnesses"]+=self.m
        return lo


def check_extension(model,bound,packet,expected_mode=None,visitor=None):
    w=bound.w
    require(w.k<=5 and w.v<=64,"recovery profile only for short roots")
    require(bound.debt<=MAX_WORDS and len(bound.open)==bound.cost["residuals"]<=MAX_OPEN_ROOTS,
            "residual work ceiling")
    stats=Counter()
    meter=Meter()
    nominal=bound.lo.copy()
    actual_gap=0
    last=None
    with Reader(packet,EXTRA_LIMIT) as src:
        head=vector(src.next("X",1024),6)
        mode=head[4]
        need(mode in MODES and (expected_mode is None or expected_mode==mode),"unsupported or downgraded claim")
        matches(head,["X",SCHEMA,w.sha,bound.sha,mode,list(LIMITS)],"supplement binding")
        for key,lower,upper,D in bound.open:
            q,m,n=key
            r=src.next("R")
            need(len(r)==10 and r[1:4]==[q,m,n],"missing, duplicated or unordered residual")
            stats["volume"]+=D*m**n
            if last!=(q,m):
                f=model.front(q)
                prices=model.prices(f,m)
                last=q,m
            raw=residual(prices,w.k,key)
            checker=Local(w,key,raw,meter,stats)
            val=checker.verify(r,mode)
            need(len(val)==len(lower)==len(upper) and all(a<=c<=u for a,c,u in zip(lower,val,upper)),
                 "optimum outside established bounds")
            actual_gap+=D*max(c-a for a,c in zip(lower,val))
            for i in range(w.v-1):nominal[i]+=D*(val[min(i,len(val)-1)]-lower[min(i,len(val)-1)])
            if visitor is not None:visitor(key,r,val,D)
        need(stats["volume"]==bound.debt and actual_gap<=bound.gap,"recovery ledger")
        report=[*[stats[x] for x in ("roots","volume","types","points","remaining","states","witnesses")],
                actual_gap,nominal]
        matches(src.next("EX",65536),["EX",*report],"incorrect recovery total")
        packet_hash=src.finish()
        if mode not in ("trace","sufficient"):need(stats["minimum"]==stats["points"],"minimum ledger")
        return dict(mode=mode,sha=packet_hash,bytes=src.bytes,totals=report)
