"""Range, directed rounding and forced-occurrence cross-checks."""
from .base import records,need,receipt
from .machine import weights
from .s1 import grid,enclosure,A,Q
from fractions import Fraction as F
from collections import Counter
from itertools import product,combinations
from math import ceil
import sys


def independent_exp(g):
    # Evaluate direct rational Taylor series after division by a power of
    # two, then square interval endpoints on a distinct integer grid.
    t=g/1024
    y=F(1)
    term=y
    for i in range(1,37):
        term=-term*t/i
        y+=term
    base=1<<278
    lo=((y-term)*base).__floor__()
    hi=ceil(y*base)
    for _ in range(10):
        lo,hi=lo*lo//base,-(-hi*hi//base)
    return F(lo,base),F(hi,base)


def verify_grid():
    stats=Counter()
    for j,(lo,hi,den) in enumerate(grid()):
        x,y=independent_exp(F(j,32))
        need(F(lo,den)<=x<=y<=F(hi,den),"direct exponential")
        stats["exponential_entries"]+=1
    gaps={F(i,32) for i in range(2049)}
    for p in range(5,59):
        for a in (0,1,5,32,64,1023,2047,2048):
            for b in (-1,0,1):
                g=F(a,32)+F(b,1<<p)
                if 0<=g<=65:gaps.add(g)
    for t in sorted(gaps):
        left,right=enclosure(t.numerator,t.denominator)
        need(0<=left<=right<=Q,"ticks")
        if t>=64:need((left,right)==(0,1),"large gap")
        elif t:
            x,y=independent_exp(t)
            e=t/(1<<24)
            low=(2-A)*(1-e)*x-F(1,1<<150)
            high=A*y/(1-e)+F(1,1<<150)
            need(left<=Q*max(0,low) and right>=Q*min(1,high),"S1 interval")
        else:need((left,right)==(Q,Q),"zero score gap")
        stats["edge_gaps"]+=1
    return stats


def force():
    # x is the best available score gain, y that of the obligatory token.
    pool=[(x,y) for x in (-1,0,1) for y in (-1,0,1) if y<=x]
    total=0
    for w in range(1,7):
        sets=[list(combinations(range(w),j)) for j in range(w+1)]
        for terms in product(pool,repeat=w):
            values=sorted((x for x,_ in terms),reverse=True)
            for n in range(1,w+1):
                v=values[n-1]
                test=n*v+sum(max(0,x-v) for x,y in terms)+max(y-max(x,v) for x,y in terms)
                direct=max(sum(terms[i][0] for i in chosen)+
                           max(terms[i][1]-terms[i][0] for i in chosen) for chosen in sets[n])
                need(test==direct,"forced support value")
                total+=1
    return total


def run(save):
    maxima={}
    for e in records("bracket/models.csv"):
        W=weights(e["shape"],int(e["seed"]))
        for k,x in W.items():maxima[k]=max(maxima.get(k,0),float(abs(x).max()))
        need(W["E"].shape[1]<=128 and 2<=len(W["P"])<=32,"range")
    need(max(maxima.values())<=8 and A**128<2,"power bounds")
    s=verify_grid()
    s["forced_values"]=force()
    data=dict(summary=dict(s),maximum_actual_parameters=maxima)
    receipt("constants.json",data,save)
    print(data)


if __name__=="__main__":run("--save" in sys.argv)
