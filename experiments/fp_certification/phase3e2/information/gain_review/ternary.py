"""Independent arithmetic test of T1 on the special binary/ternary subclass."""
from pathlib import Path
from collections import Counter
from itertools import combinations_with_replacement
from math import prod
import json
from review import check, move


def verify(shape,r,b,counts):
    n=prod(shape)
    R=n*r
    def step(active,g,m,passed,initial,paid):
        counts["visits"]+=1
        if not active:
            return
        h=len(active)
        check(h+m==r+paid and g+sum(prod(x) for x,t in active)==R,"conservation")
        idx=max(range(h),key=lambda i:move(active[i][0])[:2])
        p,flag=active[idx]
        w,spec,sons=move(p)
        if not w:
            counts["saturated"]+=1
            return
        check(m*w<=g,"min award")
        x,y=sons
        w1,_,_=move(x)
        w2,_,_=move(y)
        check((spec and 3*w==prod(p) and (2*w1==w2 or not x)) or (not spec and 2*w==prod(p) and w1==w2),
              ("sibling structure",p,x,y,w,w1,w2))
        if all(z!=shape for z,_ in active):
            D=[prod(z) for z,free in active if free]
            check(4*R<=18*g+(9*h-15*m)*w,("global",shape,h,m,g,w))
            bill=9*len(D)*w+sum(18*c-6*w for c in passed)
            check(4*(R-initial*n)<=bill,("subtree",shape,D,passed,w))
            counts["induction"]+=1
            counts["tight"]+=int(4*(R-initial*n)==bill)
            if shape==(3,3,3,3) and r==1 and paid==3 and D and sorted(D)==[18,27] and passed==(12,):
                check(4*R==18*g+(9*h-15*m)*w and w==9,"81 witness")
                counts["witness_81"]+=1
        if paid>=b:
            return
        left=active[:idx]+active[idx+1:]
        step((*left,(x,flag),(y,flag)),g,m,passed,initial,paid+1)
        for keep,through in ((x,y),(y,x)):
            c=prod(through)
            step((*left,(keep,False)),g+c,m+1,(*passed,c) if flag else passed,initial,paid+1)
    for q in range(r+1):
        step(((shape,True),)*(r-q),q*n,q,(),q,0)


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    counts=Counter()
    for k in range(1,5):
        for shape in combinations_with_replacement((2,3,4,6,8),k):
            counts["shapes"]+=1
            for r,b in ((1,6),(2,5)):
                verify(shape,r,b,counts)
    check(counts["witness_81"]>0,"missed the tight witness")
    payload=json.dumps(dict(counts),indent=2,sort_keys=True)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
