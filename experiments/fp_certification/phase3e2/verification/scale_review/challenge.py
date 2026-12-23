"""Small-domain exact audits separate from the scaled model implementation."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,combinations_with_replacement,product
from math import comb
from pathlib import Path
from random import Random
import json
from .schedules import canonical,check,gains,offline,pair_path,require,solve
from .density import density,systematic,limited_support
from ....phase3c import arithmetic as fp


def ceil_div(a,b):
    return -((-a)//b)


@lru_cache(None)
def exponential(gap):
    """Independent enclosure for exp(-gap/I), via the positive series and reciprocals."""
    I=fp.ONE
    require(0<=gap<=200*I,"domain")
    if not gap:return F(1),F(1)
    x=F(gap,256*I)
    # Sum through order 56, then bound remaining ratios by x/58.
    s=p=F(1)
    for n in range(1,57):
        p=p*x/n
        s+=p
    upper=s+p*x/57/(1-x/58)
    Q=1<<280
    lo=(Q*upper.denominator)//upper.numerator
    hi=ceil_div(Q*s.denominator,s.numerator)
    for _ in range(8):
        lo=lo*lo//Q
        hi=ceil_div(hi*hi,Q)
    return F(lo,Q),F(hi,Q)


def s1():
    I=fp.ONE
    u=F(1,1<<24)
    eta=F(1,1<<150)
    test={0,1,-1,3,-3,(1<<23)-1,-(1<<23),1<<23}
    for v in (-100,-92,-72,-64,-42,-1,1,12,32,64,95):
        for d in (-1,0,1):
            test.add(fp.rn(v*I+d*(I>>18)))
    counts={"gap_zero":0,"near":0,"far":0}
    for s,m,c in combinations_with_replacement(sorted(test),3):
        g=c-s
        h=fp.exp_neg(fp.rn(s-m))
        left,right=exponential(c-m)
        wl=left*F(h,I)
        wr=right*F(h,I)
        if not g:
            require(wl==wr==1,"equal maximum")
            counts["gap_zero"]+=1
        elif g>=64*I:
            require(0<=wl<=wr<F(1,1<<44),"large gap")
            counts["far"]+=1
        else:
            e=u*F(g,I)
            l,r=exponential(g)
            # Cross the endpoints in the stricter direction to prove this test.
            require((1-u)*(1-e)*r-eta<=wl and wr<=(1+u)*l/(1-e)+eta,"small gap")
            counts["near"]+=1
    return counts


def lattice():
    # Exhaust every small-grid signed signal, loss and nonnegative interval.
    q=4
    intervals=list(combinations_with_replacement(range(5),2))
    total=0
    def lo(a,U):
        return min(a*U[0],a*U[1])//q
    for a,b,c,e,W,Z in product(range(-4,5),range(-4,5),range(4),range(4),intervals,intervals):
        g=lo(lo(a,Z)+b,W)
        h=lo(lo(-c,Z)-e,W)
        f=lo(lo(a-c,Z)+b-e,W)
        require(g+h<=f<=g,"rounded inequality")
        total+=1
    return total


def s2():
    total=0
    # Each slot has the maximum, one earlier low token, and the last low token.
    # Costs are increments -1,0,1. Multiple occurrences of the witness are legal.
    for width in range(1,5):
        choices=list(product(range(3),repeat=width))
        for points in product(range(-1,2),repeat=2*width):
            earlier=points[:width]
            forced=points[width:]
            best=[min(a,b) for a,b in zip(earlier,forced,strict=True)]
            ordered=sorted(best)
            answers=[None]*(width+1)
            for seq in choices:
                if 2 not in seq:continue
                n=width-seq.count(0)
                value=sum(earlier[i] if t==1 else forced[i] if t==2 else 0 for i,t in enumerate(seq))
                if answers[n] is None or answers[n]>value:answers[n]=value
            for n in range(1,width+1):
                candidate=sum(ordered[:n])+min(z-min(p,ordered[n-1])
                    for p,z in zip(best,forced,strict=True))
                require(candidate==answers[n],"mandatory-hit mismatch")
                total+=1
    domains=0
    for K,V in product(range(2,7),range(2,6)):
        count={}
        for word in product(range(V),repeat=K):
            m=max(word)
            q=word[-1]
            less=[m-v for v in word[:-1] if v<m]  # reversed low token order
            key=q,m,len(less),max(less,default=0)
            count[key]=count.get(key,0)+1
        formula={}
        for m in range(V):
            for q in range(m+1):
                formula[q,m,0,0]=1
                for n in range(1,K-int(q<m)):
                    for r in range(1,m+1):
                        formula[q,m,n,r]=comb(K-1,n)*(r**n-(r-1)**n)
        require(count==formula,"rank census")
        domains+=V**K
    return dict(optimizations=total,members=domains)


def s3():
    count=0
    for width in range(1,8):
        for seq in product((-1,0,2),repeat=width):
            # -1 is an ineligible rank, 0 an eligible zero reward.
            direct=[0]*width
            for mask in range(1<<(width-1)):
                possible=0
                start=0
                for end in range(1,width+1):
                    if end==width or mask>>(end-1)&1:
                        if min(seq[start:end])>=0:possible+=sum(seq[start:end])
                        start=end
                direct[mask.bit_count()]=max(direct[mask.bit_count()],possible)
            runs=[0,[],[]]
            i=0
            while i<width:
                if seq[i]<0:
                    i+=1
                    continue
                j=i
                while j<width and seq[j]>=0:j+=1
                cost=int(i>0)+int(j<width)
                if cost:runs[cost].append(sum(seq[i:j]))
                else:runs[0]+=sum(seq[i:j])
                i=j
            a,b,f=canonical(runs[1],runs[2],runs[0])
            opt=offline(a,b,f)
            require(all(direct[j]==opt[min(j,len(opt)-1)] for j in range(width)),"run costs")
            count+=1
    return count


def paths(n,m):
    for positions in combinations(range(n+m),n):
        yield "".join("1" if i in positions else "2" for i in range(n+m))


def schedules():
    checked=labels=max_support=0
    for n,m in product(range(4),repeat=2):
        for singles,doubles,free in product(combinations_with_replacement(range(1,4),n),
                                           combinations_with_replacement(range(1,5),m),(0,1)):
            solution=solve(singles,doubles,free)
            require(check(singles,doubles,free,solution),"instance")
            a,b,f=canonical(singles,doubles,free)
            opts=solution["opt"]
            bound=solution["budget"]
            best=0
            for path in paths(n,m):
                g=gains(a,b,f,path)
                ratio=[u/v if v else 1 for u,v in zip(g,opts,strict=True)]
                best=max(best,min(ratio))
                cost=sum(ratio[j]*p for j,p in bound.items())
                require(cost<=solution["randomized"],"enumerated dual")
                labels+=1
            require(best==solution["deterministic"],"deterministic path")
            max_support=max(max_support,len(solution["policy"]))
            checked+=1
    theory=0
    for n,m,f in product(range(1,8),range(1,6),(0,F(3,5),12)):
        x,y=[1]*n,[2]*m
        optimum=solve(x,y,f)
        formula=density(n,m,f)
        for tag in ("randomized","deterministic"):
            require(optimum[tag]==formula[tag],"density theorem")
        optimum["policy"]=systematic(formula["marginals"])
        require(check(x,y,f,optimum),"systematic shift")
        if m==1:
            require(limited_support(n,n+1,f)==formula["randomized"],"support size")
            require(len(optimum["policy"])==n+1,"support lower bound")
        theory+=1
    example=solve([1,1],[3])
    require(example["randomized"]==F(5,7) and example["deterministic"]==F(1,2),"strict separation")
    return dict(exhaustive_instances=checked,enumerated_paths=labels,max_policy_size=max_support,
                density_cases=theory,strict_separation=example)


def main():
    results=dict(S1=s1(),lattice=lattice(),S2=s2(),S3_intervals=s3(),S3_unknown=schedules())
    doc=json.dumps(results,indent=2,default=str,allow_nan=False)+"\n"
    path=Path(__file__).with_name("results.json")
    if path.exists():require(path.read_text(encoding="utf8")==doc,"challenge changed")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(doc)
    print(doc)


if __name__=="__main__":main()
