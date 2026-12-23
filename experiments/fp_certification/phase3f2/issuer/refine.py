"""Untrusted T1b/T1c producer. Reconstruct only the signed residuals.
No label file, old solution, initial answer table, or query-ID file is accepted.
"""
from contextlib import ExitStack
from itertools import combinations,product
from math import prod
from .emit import ensure,stream,digest,wire,SCHEMA,LIMITS,EXTRA_LIMIT
from .emit import MAX_POINTS,MAX_UNDECIDED,MAX_STATES,MAX_STATE_TOTAL,MAX_WORDS,MAX_OPEN_ROOTS,MAX_TYPES
from ...phase3f.pilot.base import sc,np
from ...phase3f.pilot.supports import terms
from ...phase3f.pilot.quotient import engine as optimizer,classes
from ...phase3c.arithmetic import forward


class Budget(Exception):pass


def cap(ok,msg):
    if not ok:raise Budget(msg)


def inspect(t,lib,key,restrictions):
    q,m,n=key
    k=t.k
    H=sc.enclosure(lib,t,q)
    A,B=(terms(t,H,q,m,d) for d in (False,True))
    unsafe=set()
    blocked=set()
    undecided={}
    counts=[0,0,0]
    for prefix in combinations(range(k-1),n):
        for start in range(0,m**n,4096):
            y=np.arange(start,min(m**n,start+4096))
            x=np.full((k,len(y)),m,np.uint8)
            x[-1]=q
            support=np.zeros(len(y),np.uint64)
            for i in reversed(prefix):
                y,r=np.divmod(y,m)
                x[i]=r
                support|=np.uint64(1)<<r.astype(np.uint64)
            if not n:support.fill(1)
            # Large intermediate signed coefficients are range checked in terms().
            def prices(table):
                value=table[0,x[0]].copy()
                for slot in range(1,k):value+=table[slot,x[slot]]
                return value
            known=prices(A).min(axis=1)>=16
            off=prices(B).max(axis=1)>=16
            ensure(not (known&off).any(),"inconsistent S1 tables")
            counts[0]+=int(known.sum())
            counts[1]+=int(off.sum())
            unknown=np.flatnonzero(~(known|off))
            counts[2]+=len(unknown)
            cap(counts[2]<=MAX_UNDECIDED,"unresolved member limit")
            unsafe.update(np.unique(support[~known]).tolist())
            blocked.update(np.unique(support[off]).tolist())
            cap(len(unsafe)<=MAX_TYPES,"too many support types")
            for j in unknown:undecided.setdefault(int(support[j]),[]).append(tuple(x[:,j].tolist()))
    for seqs in undecided.values():seqs.sort()
    ensure(blocked<=unsafe and unsafe-blocked<=undecided.keys(),"signed support")
    fingerprint=digest(wire([sorted(unsafe),sorted(blocked),sorted(undecided.items())]))
    return unsafe,blocked,undecided,counts,fingerprint


def types(a):
    return a.bit_count(),[i for i in range(a.bit_length()) if a>>i&1]


def implied(h,family):
    left=h
    for t in family:
        if not (t&~h):left&=~t
    return left==0


class Workspace:
    def __init__(self,proposal,optimer):
        self.p=proposal
        self.opt=optimer
        self.charged=0
        self.asked=0
        self.evaluated=0

    def pay(self,groups):
        count=prod(len(x)+1 for x in groups)
        cap(count<=MAX_STATES,"per-quotient ceiling")
        self.charged+=count
        cap(self.charged<=MAX_STATE_TOTAL,"cumulative state ceiling")


class Root:
    def __init__(self,work,query):
        self.work=work
        self.key,self.L,self.U,self.D=query
        q,m,n=self.key
        self.m=m if n else 1
        self.n=n or 1
        self.p=work.p
        self.J,self.K,self.pool,self.counts,self.digest=inspect(self.p.t,self.p.lib,self.key,work)
        self.cache={}
        self.symbols={}

    def solve(self,H):
        S=frozenset(H)
        if S not in self.cache:
            part=classes(self.m,S)
            self.work.pay(part)
            word,N,gg=self.work.opt(self.m,self.n,sorted(S))
            ensure(part==gg,"orbit mismatch")
            self.cache[S]=word,gg
        return self.cache[S]

    def snapshot(self,J,K):
        lower,Jg=self.solve(J)
        upper,Kg=self.solve(K)
        return [Jg,Kg,lower,upper]

    def point(self,x):
        if x not in self.symbols:
            self.work.asked+=1
            cap(self.work.asked<=MAX_POINTS,"scalar queries")
            y=forward(self.p.net.weights,x)
            m=max(x)
            j=max([u for u in range(len(y)) if u!=m],key=y.__getitem__)
            s=0 if y[m]==y[j] else 1 if y[m]>y[j] else 2
            logits=digest(b"".join(v.to_bytes(40,"little",signed=True) for v in y))
            self.symbols[x]=[list(x),j,s,logits]
        return self.symbols[x]

    def step(self,h,J,K):
        items=[]
        for seq in self.pool[h]:
            entry=self.point(seq)
            items.append(entry)
            if entry[2]!=1:
                K.add(h)
                break
        else:J.remove(h)
        return items

    def apply(self,records):
        J,K=set(self.J),set(self.K)
        for h,lines in records.items():
            if lines[-1][2]==1:J.remove(h)
            else:K.add(h)
        return J,K

    def discover(self):
        J,K=self.apply({})
        facts={}
        history=[self.snapshot(J,K)]
        for h in sorted(J-K,key=types):
            if history[-1][2]==history[-1][3]:break
            facts[h]=self.step(h,J,K)
            history.append(self.snapshot(J,K))
        ensure(history[-1][2]==history[-1][3],"failed to resolve")
        return facts,history

    def trim(self,facts):
        kept={h:items if items[-1][2]==1 else items[-1:] for h,items in facts.items()}
        for h in list(kept):
            trial={k:v for k,v in kept.items() if k!=h}
            j,k=self.apply(trial)
            if self.solve(j)[0]==self.solve(k)[0]:kept=trial
        return kept

    def named(self,initial):
        chosen=dict(initial)
        J,K=self.apply(chosen)
        for h in sorted(J-K,key=types):
            if implied(h,K):continue
            items=self.step(h,J,K)
            chosen[h]=items if items[-1][2]==1 else items[-1:]
        result={}
        for h,records in chosen.items():
            if h in K:
                if not implied(h,K-{h}):result[h]=records
            elif not implied(h,K):result[h]=records
        return result

    def check_symmetric_ideal(self,H):
        # Quotient, by class COUNTS. Compute maximal position patterns,
        # independently of the checker's named-subset deletion.
        groups=self.solve(H)[1]
        self.work.pay(groups)
        labels=[sum(1<<x for x in g) for g in groups]
        profiles={tuple((z&h).bit_count() for z in labels) for h in H}
        def covers(a,b):
            return all((a>>i).bit_count()>=(b>>i).bit_count() for i in range(self.m))
        table={}
        for a in product(*(range(len(g)+1) for g in groups)):
            r=sum(a)
            if not r:table[a]=[0];continue
            blocked=set()
            for h in profiles:
                if all(x<=y for x,y in zip(h,a,strict=True)):
                    blocked.update(i for i,t in enumerate(h) if t)
            choices=set()
            for i,t in enumerate(a):
                if t:
                    edge=0 if i in blocked else 1<<(r-1)
                    choices.update(z|edge for z in table[a[:i]+(t-1,)+a[i+1:]])
            front=[]
            for z in sorted(choices,reverse=True):
                if not any(covers(w,z) for w in front):front.append(z)
                cap(len(front)<=2048,"support antichain")
            table[a]=front
        return table[tuple(map(len,groups))]

    def force(self,facts,value):
        J,K=self.apply(facts)
        result=[]
        for t in sorted(facts):
            good=facts[t][-1][2]==1
            test,part=self.solve(K|{t} if good else J-{t})
            if test==value:
                return self.exhaust(facts,value)
            b=next(i for i,(x,y) in enumerate(zip(test,value,strict=True)) if x!=y)
            result.append([t,b,test[b],part])
        return ["force",result]

    def exhaust(self,facts,value):
        J,K=self.apply(facts)
        tags=sorted(self.J-self.K)
        cap(len(tags)<=7,"no forced lower proof")
        price=sum(len(xs) for xs in facts.values())
        for assignment in product([0,1,2],repeat=len(tags)):
            G={u for z,u in zip(assignment,tags) if z==1}
            B={u for z,u in zip(assignment,tags) if z==2}
            if (G&K) or (B-J) or len(B)+sum(len(self.pool[x]) for x in G)>=price:continue
            cap(self.solve(self.K|B)[0]!=value or self.solve(self.J-G)[0]!=value,
                "minimum not established")
        return ["exhaust"]

    def emit(self,facts,mode,snaps=None):
        J,K=self.apply(facts)
        if snaps is None:snaps=[self.snapshot(J,K)]
        opt=snaps[-1][2]
        ensure(opt==snaps[-1][3],"nonexact proof")
        lower=[]
        if mode=="all":
            ensure(all(implied(t,K) for t in J-K),"undecided named support")
            lower=["closure"]
        if mode in ("min","sym"):
            lower=self.force(facts,opt)
        if mode=="sym" and J!=K:
            cap(self.check_symmetric_ideal(J)==self.check_symmetric_ideal(K),"rank images unequal")
        self.work.pay(self.solve(J)[1])
        out=[]
        values,N,g=self.work.opt(self.m,self.n,sorted(J),out)
        ensure(values==opt,"reconstruction")
        plans=[]
        for order,bits in out:
            mask=sum(x<<i for i,x in enumerate(bits))
            plans.append([order,mask,sum(t!=u for t,u in zip(bits,bits[1:]))])
        line=["R",*self.key,self.counts,self.digest,[[t,v] for t,v in facts.items()],snaps,plans,lower]
        # Deterministic cost of the delivered verification duties. Count every
        # supplied endpoint, including repeated ones, independently of caching.
        states=sum(prod(len(b)+1 for b in part) for s in snaps for part in s[:2])+N
        if lower and lower[0]=="force":states+=sum(prod(len(y)+1 for y in x[3]) for x in lower[1])
        return line,states,len(J-K),values


def issue_extensions(base,opt,folder,modes=("trace","min","sym","all")):
    cap(base.net.k<=5 and base.net.v<=64,"short-domain mode")
    cap(base.summary[9]<=MAX_WORDS and base.summary[8]==len(base.pending)<=MAX_OPEN_ROOTS,"residual work")
    work=Workspace(base,opt)
    bill={mode:[0]*8+[base.lower.copy()] for mode in modes}
    streams={}
    outputs={}
    with ExitStack() as stack:
        for mode in modes:
            writer=stack.enter_context(stream(folder/(mode+".x"),EXTRA_LIMIT))
            writer.row(["X",SCHEMA,base.net.raw,base.sha,mode,list(LIMITS)])
            streams[mode]=writer
        for item in base.pending:
            r=Root(work,item)
            records,snaps=r.discover()
            trimmed=r.trim(records) if set(modes)&{"min","sym","all"} else records
            for name in modes:
                selected=records if name in ("trace","sufficient") else r.named(trimmed) if name=="all" else trimmed
                line,states,remain,values=r.emit(selected,name,snaps if name=="trace" else None)
                streams[name].row(line)
                tally=bill[name]
                for j,z in enumerate((1,sum(r.counts),len(selected),sum(map(len,selected.values())),remain,states,
                                      r.m,r.D*max(c-a for a,c in zip(r.L,values,strict=True)))):
                    tally[j]+=z
                cap(tally[5]<=MAX_STATE_TOTAL,"delivered DP work")
                for j in range(len(tally[-1])):
                    h=min(j,r.m-1)
                    tally[-1][j]+=r.D*(values[h]-r.L[h])
        for name,writer in streams.items():
            writer.row(["EX",*bill[name]])
            outputs[name]=dict(mode=name,sha=writer.seal(),bytes=writer.size,totals=bill[name])
    base.issuer_extra=dict(distinct_points=work.asked,state_charges=work.charged)
    return outputs
