"""Enumerate semicomplete zero-diagonal binary matrices up to simultaneous permutation."""
from collections import Counter
from fractions import Fraction as Q
from itertools import permutations,product
from pathlib import Path
import json
import os
for _var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_var]="1"
import numpy as np


def canonical(a):
    """Refine by color and neighbor counts before relabeling all tied blocks."""
    n=len(a)
    color=[0]*n
    while True:
        key=[(color[i],tuple(sorted((color[j],a[i][j],a[j][i]) for j in range(n)))) for i in range(n)]
        labels={x:i for i,x in enumerate(sorted(set(key)))}
        fresh=[labels[k] for k in key]
        if fresh==color:
            break
        color=fresh
    groups=[[i for i in range(n) if color[i]==d] for d in range(1+max(color))]
    def forms():
        for sub in product(*(permutations(group) for group in groups)):
            order=sum(sub,())
            yield tuple(tuple(a[i][j] for j in order) for i in order)
    return min(forms())


def rank(a):
    b=[list(row) for row in a]
    n=len(b)
    m=0
    for j in range(n):
        i=next((i for i in range(m,n) if b[i][j]),None)
        if i is None:
            continue
        b[m],b[i]=b[i],b[m]
        for i in range(m+1,n):
            x=b[i][j]
            if x:
                y=b[m][j]
                b[i]=[y*s-x*t for s,t in zip(b[i],b[m])]
        m+=1
    return m


def candidates(prev,r,stats,complement=False):
    n=len(next(iter(prev)))
    pats=np.asarray(list(product((0,1,2),repeat=n)),dtype=np.int64)
    inv=np.array([0]+[pow(i,-1,101) for i in range(1,101)],dtype=np.int64)
    for graph in prev:
        a=np.zeros((len(pats),n+1,n+1),dtype=np.int64)
        a[:,:n,:n]=graph
        a[:,:n,n]=pats!=1
        a[:,n,:n]=pats!=2
        stats["extensions"]+=len(pats)
        # The modular test can only prefilter. Exact integer elimination follows.
        b=(1-a) if complement else a.copy()
        pivots=np.zeros(len(a),dtype=int)
        for j in range(n+1):
            pick=(b[:,:,j]!=0)
            ok=np.any(pick,axis=1)
            row=pick.argmax(axis=1)
            chosen=b[np.arange(len(a)),row,:].copy()
            chosen=chosen*inv[chosen[:,j],None]%101
            b=(b-b[:,:,j,None]*chosen[:,None,:])%101
            pivots+=ok
        for item in a[pivots<=r]:
            aa=tuple(tuple(int(t) for t in row) for row in item)
            if rank(complementary(aa) if complement else aa)<=r:
                stats["admissible_extensions"]+=1
                yield canonical(aa)


def complementary(a):
    return tuple(tuple(1-t for t in row) for row in a)


def solve(a,c):
    """Solve S x=1 and test PD by positive rational pivots."""
    n=len(a)
    u=(1-c)/2
    b=[[Q(1) if i==j else u*int(a[i][j]!=a[j][i]) for j in range(n)]+[Q(1)] for i in range(n)]
    for j in range(n):
        p=b[j][j]
        if p<=0:
            return None
        b[j]=[z/p for z in b[j]]
        for i in range(n):
            if i!=j and b[i][j]:
                b[i]=[x-b[i][j]*y for x,y in zip(b[i],b[j])]
    return [row[-1] for row in b]


def evaluate(items,complement=False):
    counts=Counter()
    largest={}
    for a in sorted(items):
        r=rank(complementary(a) if complement else a)
        counts["rank_"+str(r)]+=1
        if r<2:
            continue
        c=Q(2,3) if complement else min(Q(r-2,r),Q(2,3))
        x=solve(a,c)
        if x is None:
            counts["non_pd"]+=1
        elif min(x)<=0:
            counts["boundary"]+=1
        else:
            counts["positive"]+=1
            t=sum(x)
            if r not in largest or t>largest[r][0]:
                largest[r]=(t,x,a)
            if t==r and any(a[i][j]!=a[j][i] for i in range(len(a)) for j in range(i)):
                counts['asymmetric_equal']+=1
            if t>r:
                counts["violations"]+=1
    return dict(counts),{r:dict(total=str(t),weights=list(map(str,x)),matrix=a)
                         for r,(t,x,a) in largest.items()}


def full(r,cap,complement=False):
    prev={((0,),)}
    result=[]
    for n in range(2,cap+1):
        stats=Counter()
        prev=set(candidates(prev,r,stats,complement))
        counts,ext=evaluate(prev,complement)
        item=dict(n=n,unlabeled=len(prev),**stats,**counts,maximum=ext)
        result.append(item)
        print(n,len(prev),counts,{k:v["total"] for k,v in ext.items()},flush=True)
        if not prev:
            break
    return result


def compare_or_save(path,payload,save=False):
    """Default is read-only. Explicit --save creates a new receipt exclusively."""
    if save:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            f.write(payload)
        print("created",path.name)
    else:
        if path.read_text(encoding="utf-8")!=payload:
            raise ArithmeticError("receipt mismatch, no files modified: "+path.name)
        print("verified",path.name)


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--rank",type=int,choices=(4,5),default=5)
    parser.add_argument("--complement",action="store_true")
    parser.add_argument("--save",action="store_true",help="Create a missing receipt. An existing file is never overwritten.")
    args=parser.parse_args()
    result=full(args.rank,11,args.complement)
    if result[-1]["unlabeled"]!=0:
        raise ArithmeticError("incomplete enumeration")
    name=("d" if args.complement else "r")+str(args.rank)+".json"
    if not args.complement and args.rank==4:
        name="search.json"
    compare_or_save(Path(__file__).with_name(name),json.dumps(result,indent=2)+"\n",args.save)
