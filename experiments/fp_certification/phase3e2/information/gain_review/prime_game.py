"""End-to-end finite games for V, including the bare triple at final score one."""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement
from math import prod
from pathlib import Path
import json
from prime import check,factor,move
from review import play


def axis_cases(report):
    stats=Counter()
    for d in range(1,5):
        for shape in combinations_with_replacement(range(2,19),d):
            q=[(shape,False,0)]
            stats["shapes"]+=1
            while q:
                a,tag,h=q.pop()
                n=prod(a)
                if n<2 or h>=4:
                    continue
                if tag:
                    p,k=factor(n//3)
                elif n>3 and n//(n&-n)==3:
                    p,k=2,1
                else:
                    p,k=factor(n)
                i=next(i for i,t in enumerate(a) if t%p==0)
                t=a[i]//p*k
                left=a[:i]+(t,)+a[i+1:]
                right=a[:i]+(a[i]-t,)+a[i+1:]
                x,y,f=move(n,tag)
                check((x,y)==(prod(left),prod(right)),("axis",a,tag,n,x,y,p,k))
                check(not tag or not f,("nested tags",n))
                stats["paid_nodes"]+=1
                stats["marked"]+=int(tag)
                q.extend(((left,False,h+1),(right,f,h+1)))
    report["axes"]=dict(stats)


def award(n,r,s,bmax,tally):
    R=n*r
    @lru_cache(None)
    def worst(forest,b):
        if not forest:
            return 0
        i=max(range(len(forest)),key=lambda i:move(*forest[i])[0])
        x,y,f=move(*forest[i])
        if b==0 or x==0:
            tally["stopped"]+=1
            tally["one"]+=int(x==1)
            return 0
        rest=forest[:i]+forest[i+1:]
        outcomes=[(x,((y,f),)),(y,((x,False),))]
        if len(forest)<s:
            outcomes.append((0,((x,False),(y,f))))
        return min(c+worst(tuple(sorted(rest+updates)),b-1) for c,updates in outcomes)
    curve=[min((r-i)*n+worst(((n,False),)*i,b) for i in range(r+1)) for b in range(bmax+1)]
    tally["states"]+=worst.cache_info().misses
    worst.cache_clear()
    return curve


def games(report):
    trace=Counter()
    worst=Q(1)
    ex={}
    for n in range(2,28):
        for r in range(1,4 if n<=5 else 3 if n<=10 else 2):
            for s in range(r,min(r*n,12 if n*r<=14 else 5 if n*r<=20 else 3)+1):
                end=r*(n-1)+1
                baseline=play((n,),r,s,end,"opt",trace)
                actual=award(n,r,s,end,trace)
                for b,(g,o) in enumerate(zip(actual,baseline)):
                    check(8*o<=19*g<=19*o,("finite",n,r,s,b,g,o))
                    trace["points"]+=1
                    if o>0:
                        trace["positive"]+=1
                        if Q(g,o)<worst:
                            worst=Q(g,o)
                            ex=dict(n=n,r=r,s=s,b=b,G=g,opt=o,ratio=str(worst))
    report["games"]=dict(counts=dict(trace),worst=ex)


def proofs(report):
    K=Q(19,8)
    A=Q(14,3)
    B=Q(5,3)
    check(2*K-B==Q(37,12) and K-B==Q(17,24),"fees")
    check(2*K+3>Q(121,16) and Q(49,121)*3*K*Q(4,11)>1,"eleven")
    check(2*K-B+A*Q(8,57)*Q(44,5)>=Q(44,5),"three")
    check(2*K-B+A*Q(4,27)*9>=9,"three very large")
    check(K+A*Q(4,19)*9-B>=9,"one side")
    check(5*Q(19,10)==4*K,"joint zero")
    for u in (1,Q(11,8)):
        check(min(3*K,K+A*u-B)>=5*u+Q(1,4),"joint small")
    for u in (Q(11,8),Q(7,4)):
        check(min(2*K,A*u-B)+min(2*K,A*Q(8,11)*u-B)>=5*u+Q(1,4),"joint large")
    witness=[]
    for n,f,w in ((19,False,4),(15,True,3),(6,False,1)):
        x,y,t=move(n,f)
        check(x>=w and max(move(x)[0],move(y,t)[0])<=w,("witness",n,x,y,w))
        witness.append(dict(n=n,tag=f,score=w,children=[x,y],fee=str(2*K*w)))
    report["witness"]=witness


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    report={}
    proofs(report)
    axis_cases(report)
    games(report)
    payload=json.dumps(report,indent=2)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
