"""Direct pointwise oracle for guard/*.py using artificial additive tables.

The implementation under review sees only integer tables and a local H
predicate. Only the *test oracle* expands small Cartesian cells. No historical
or prospective models, truth values, or result directories are accessed.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product,combinations
from math import prod
from random import Random
from copy import deepcopy
import os

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from .. import solver,check
from ....phase3d2 import experiment

T=16
L=-(1<<32)
S=(T-L)//2
SENTINEL=1<<62


def require(flag,reason):
    if not flag:
        raise ArithmeticError(reason)


class H:
    """Any deterministic eligible-cell rule. Does not assume downward closure."""
    def __init__(self,mode):
        self.mode=mode

    def prove(self,axes,rivals):
        k=prod(map(len,axes))
        data=sum((a+1)*sum(v+1 for v in row) for a,row in enumerate(axes))
        def payload(j):
            if self.mode==0:
                return False
            if self.mode==1:
                return True
            if self.mode==2:
                return k>1
            return (data+5*k+j*self.mode)%7<4
        return [dict(rival=j,weighted=1 if payload(j) else -1) for j in rivals]


def scalar(*rows):
    return [[[(int(t),int(t))] for t in row] for row in rows]


def table(specs,rng=None,wide=False):
    roots=[]
    A=[]
    B=[]
    for key,spec in enumerate(specs):
        m=63-key
        nr=len(spec[0][0])
        zero=[(0,0)]*nr
        rows=list(spec)+[[zero] for i in range(4-len(spec))]
        names=[]
        ids=[]
        for i,row in enumerate(rows):
            tokens=([m] if i==3 else (sorted(rng.sample(range(0,57),len(row)))
                           if rng is not None else list(range(len(row)))))
            names.append(tokens)
            rep=[]
            for values in row:
                f=[T if i==0 else 0]*64
                s=f.copy()
                f[m]=s[m]=0
                for j,(x,y) in enumerate(values):
                    require(x<=y,"point domination")
                    f[j]=x if wide else S*x+(L if i==0 else 0)
                    s[j]=y if wide else S*y+(L if i==0 else 0)
                rep.append(len(A))
                A.append(f)
                B.append(s)
            ids.append(rep)
        roots.append((key,names,ids,m))
    a=np.array(A,dtype=np.int64)
    b=np.array(B,dtype=np.int64)
    require(np.all(a<=b) and max(np.abs(a).max(),np.abs(b).max())<1<<59,"domain")
    a.setflags(write=False)
    b.setflags(write=False)
    return roots,a,b


def replace_axis(box,i,keep):
    p,axes,ids,m=box
    selected=set(keep)
    require(selected and selected<set(axes[i]),"nontrivial split")
    answer=[]
    for take in (True,False):
        a,b=[r.copy() for r in axes],[r.copy() for r in ids]
        a[i]=[v for v in axes[i] if (v in selected)==take]
        b[i]=[num for t,num in zip(axes[i],ids[i]) if (t in selected)==take]
        answer.append((p,a,b,m))
    return answer


def all_scores(box,f,s):
    """Use complete tiny tuples. Sparse Python coordinates avoid sentinels."""
    _,axes,ids,m=box
    arr=[dict(zip(row,idx)) for row,idx in zip(axes,ids,strict=True)]
    return {x:tuple(tuple(sum(int(t[arr[i][v],j]) for i,v in enumerate(x)) if j!=m else SENTINEL
                 for j in range(64)) for t in (f,s)) for x in product(*axes)}


def profile(root,cell):
    pts=[x for x in product(*cell[1])]
    corners=list(zip(*(root[x][0] for x in pts),strict=True))
    low=[min(e) for e in corners]
    signal=min(min(root[x][1]) for x in pts)
    return low,signal


def old_cut(cell,row,table,policy):
    options=cell[1]
    rival=min(range(64),key=lambda j:row[j])
    candidates=[]
    for k,column in enumerate(options[:-1]):
        if len(column)==1:
            continue
        if policy=="middle":
            candidates.append(((len(column),-k),k,column[:len(column)//2]))
        else:
            rank=dict(zip(column,[int(table[p,rival]) for p in cell[2][k]]))
            low=min(rank.values())
            eligible=[v for v in column if row[rival]+rank[v]-low>=T]
            if eligible:
                other=[v for v in column if v not in eligible]
            else:
                other=sorted(column,key=lambda v:(rank[v],v))[:len(column)//2]
            key=F(len(eligible),len(column)),max(rank.values())-low,len(column),-k
            candidates.append((key,k,other))
    _,k,rows=max(candidates)
    return replace_axis(cell,k,rows)


def retirement(points,cell):
    """Direct quantifiers on actual members, no min/max axis subtraction."""
    domain=list(product(*cell[1]))
    def blocked(part):
        return any(max(x)<L for x in zip(*(points[t][1] for t in part),strict=True))
    if blocked(domain):
        return ("retire",None,None)
    for i,opts in enumerate(cell[1][:-1]):
        if len(opts)<2:
            continue
        active=[]
        for v in opts:
            fiber=[x for x in domain if x[i]==v]
            if all(min(points[x][0])>=T for x in fiber):
                active.append(v)
            elif not blocked(fiber):
                break
        else:
            require(len(active)<len(opts),"failed parent cannot be wholly certified")
            return ("finish",i,active) if active else ("retire",None,None)
    return None


def rescue(points,cell,prior):
    """Optimize over every proper child, instead of constructing safe slices."""
    saved=set()
    for child in prior:
        data=set(product(*child[1]))
        if all(min(points[x][0])>=T for x in data):
            saved.update(data)
        elif all(min(points[x][1])>=L for x in data):
            return None
    candidates=[]
    for i,row in enumerate(cell[1][:-1]):
        for k in range(1,len(row)):
            for selected in combinations(row,k):
                group=set(product(*replace_axis(cell,i,selected)[0][1]))
                if not saved<group:
                    continue
                if all(min(points[x][0])>=T for x in group):
                    candidates.append((len(group),-i,list(selected)))
    if not candidates:
        return None
    _,i,chosen=max(candidates)
    return -i,chosen


def oracle(start,f,s,model,policy,version,depth):
    points={a[0]:all_scores(a,f,s) for a in start}
    batch=[(v,False) for v in start]
    data=dict(records=[],proofs=[])
    trace=[]
    for d in range(depth+1):
        nxt=[]
        for cell,stop in batch:
            root=points[cell[0]]
            j=len(data["records"])
            ax=cell[1]
            n=prod(map(len,ax))
            row,gate=profile(root,cell)
            approved=received=int(min(row)>=T)
            if not approved and gate>=L:
                evidence=model.prove(ax,[i for i,t in enumerate(row) if t<T])
                received=int(all(item["weighted"]>0 for item in evidence))
                data["proofs"].append([j,evidence])
            data["records"].append([cell[0],d,ax,approved,received,n,min(row),gate])
            if approved or stop or n==1 or d==depth:
                continue
            if version=="prune" and gate<L:
                earlier=retirement(root,cell)
                if earlier is not None:
                    name,axis,chosen=earlier
                    if name=="retire":
                        trace.append([j,"retire"])
                    else:
                        left,right=replace_axis(cell,axis,chosen)
                        trace.append([j,"finish",axis,chosen])
                        nxt.extend(((left,False),(right,True)))
                    continue
            proposed=old_cut(cell,row,f,policy)
            if version!="vanilla" and gate<L and d+1==depth:
                repair=rescue(root,cell,proposed)
                if repair is not None:
                    axis,chosen=repair
                    proposed=replace_axis(cell,axis,chosen)
                    trace.append([j,"rescue",axis,chosen])
            nxt.extend((kid,False) for kid in proposed)
        batch=nxt
    return data,trace


def replay(ledger,roots):
    credited=[{},{}]
    pending=[]
    calls=[]
    levels=Counter()
    table=dict(ledger["proofs"])
    for i,row in enumerate(ledger["records"]):
        p,d,axes,f,ok,n,lo,s=row
        unit=max(0,(i-roots)//2+1)
        levels[(d,"groups")]+=1
        levels[(d,"volume")]+=n
        if i in table:
            calls.append((p,d,axes,table[i]))
        for mode,condition in enumerate((f,ok)):
            if condition:
                for x in product(*axes):
                    credited[mode].setdefault(x,(unit,d,n))
        if i+1>=roots and (i+1-roots)%2==0:
            pending.append((len(calls),sum(v for (k,tag),v in levels.items() if tag=="volume")))
    return credited,calls,levels,pending


def inspect(start,f,s,model,policy,depth,stats):
    # The proposed policy and checker never see the oracle's point table.
    ans={}
    untouched=deepcopy(start)
    for tag in ("vanilla","terminal","prune"):
        given,trace,cost=solver.grow(start,f,s,model,policy,tag,depth)
        require(start==untouched,"mutated input")
        expected,edits=oracle(start,f,s,model,policy,tag,depth)
        require(given==expected and trace==edits,"not same policy")
        evidence=check.verify(start,f,s,model,policy,tag,given,trace,limit=depth)
        if tag=="vanilla" and depth==4:
            old,_=experiment.evaluate(start,f,s,model,policy)
            require(old==given,"frozen legacy differs")
            stats["frozen_baselines"]+=1
        credits,orders,levels,spent=replay(given,len(start))
        require(sum(z["counts"].get("nodes",0) for z in cost)==len(given["records"]),"nodes")
        require(sum(z["counts"].get("inspected",0) for z in cost)==sum(t[5] for t in given["records"]),
                "total checked volume")
        require(sum(z["counts"].get("H_calls",0) for z in cost)==len(orders),"additional calls")
        stats.update("action_"+r[1] for r in trace)
        stats["runs"]+=1
        stats["records"]+=len(given["records"])
        stats["H_attempted"]+=len(orders)
        stats["H_received"]+=sum(int(t[4] and not t[3]) for t in given["records"])
        stats["sibling_cuts"]+=len(spent)-1
        ans[tag]=(credits,orders,levels,spent,evidence)
    before=ans["vanilla"]
    for tag in ("terminal","prune"):
        after=ans[tag]
        check.compare(before[-1],after[-1],tag)
        require(before[1]==after[1],"additional direction lists")
        require(all(after[2][q]<=before[2][q] for q in after[2]),"depth fees")
        if tag=="terminal":
            require(before[2]==after[2] and before[3]==after[3],"paired fees")
        for b,(old,new) in enumerate(zip(before[0],after[0])):
            require(old.keys()<=new.keys(),"positive lost")
            for x,(price,d,n) in old.items():
                new_price,new_d,new_n=new[x]
                require(new_price<=price and new_d<=d and new_n>=n,"earlier or larger violated")
                stats["positive_owner_comparisons"]+=1
                stats["larger_first_group"]+=int(new_n>n)
                stats["earlier_delivery"]+=int(new_price<price)
        for i,(calls,volume) in enumerate(before[3]):
            fresh_calls,fresh_volume=after[3][min(i,len(after[3])-1)]
            stats["sibling_prefix_pairs"]+=1
            stats[tag+"_H_prefix_increase"]+=int(fresh_calls>calls)
            stats[tag+"_volume_prefix_increase"]+=int(fresh_volume>volume)
    return ans


def sample(repetitions=240):
    rng=Random(906)
    stats=Counter()
    for i in range(repetitions):
        nr=1+i%3
        specs=[]
        for j in range(1+i%2):
            shape=[rng.randrange(1,5) for _ in range(3)]
            spec=[]
            for width in shape:
                axes=[]
                for option in range(width):
                    pairs=[]
                    for column in range(nr):
                        hi=rng.randrange(-3,5)
                        low=hi-rng.randrange(0,4)
                        pairs.append((low,hi))
                    axes.append(pairs)
                spec.append(axes)
            specs.append(spec)
        roots,f,s=table(specs,rng)
        for policy in ("middle","signal"):
            inspect(roots,f,s,H(i%7),policy,i%5,stats)
    return stats
