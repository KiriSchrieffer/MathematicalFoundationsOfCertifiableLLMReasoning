"""Adversarial examples and finite checks on changed assumptions."""
from .base import OUT,need,receipt
from .language import literal,Language,curve
from .information import root
from functools import lru_cache
from itertools import product
from math import isqrt
from collections import Counter
import sys,json


def thresholds(m,B):
    # Change only the geometry of allowed tests, keeping all cells and their labels.
    @lru_cache(None)
    def f(a,b,c,d,k):
        if not any(a<=i<b and c<=j<d for i,j in B):return (b-a)*(d-c)
        if not k:return 0
        offers=[0]
        for l in range(k):
            for j in range(a+1,b):offers.append(f(a,j,c,d,l)+f(j,b,c,d,k-l-1))
            for j in range(c+1,d):offers.append(f(a,b,c,j,l)+f(a,b,j,d,k-l-1))
        return max(offers)
    return [f(0,m,0,m,i) for i in range(5)]


def onecut(p,s):
    m=len(p)
    # Try all nonempty clean prefixes, suffixes, row and column choices.
    # Every payoff is computed on the concrete pair distribution.
    a,b=0,0
    bad=[(j,s+j) for j in range(s)]
    for w in product([0,1],repeat=m):
        if not any(w[i] and w[j] for i,j in bad):
            a=max(a,sum(p[i][j] for i in range(m) for j in range(m) if w[i] and w[j]))
        if not any(w[i] or w[j] for i,j in bad):
            a=max(a,sum(p[i][j] for i in range(m) for j in range(m) if w[i] or w[j]))
        if not any(w[i] for i,j in bad):
            b=max(b,sum(sum(row) for i,row in enumerate(p) if w[i]))
        if not any(w[j] for i,j in bad):
            b=max(b,sum(p[i][j] for i in range(m) for j in range(m) if w[j]))
    return [a,b]


def stability():
    # Enumerate bad concrete points, with no compression by their type.
    counts=Counter()
    for m,n,pos in ((2,2,1),(2,3,1),(3,2,1),(3,1,3),(4,1,2)):
        _,policies,N=root(m,n,pos)
        table=[]
        for h in range(1<<N):
            scores=[0]*m
            for A,b in policies.items():
                if h&A:continue
                for j in range(b,m):scores[j]=max(scores[j],A.bit_count())
            table.append(scores)
        sharp=[0]*(m+1)
        for early,curve0 in enumerate(table):
            free=((1<<N)-1)^early
            diff=free
            while diff:
                t=min(m,diff.bit_count())
                other=table[early|diff]
                bound=pos*(m**n-(m-t)**n)
                for b in range(m):
                    need(curve0[b]-other[min(m-1,b+1)]<=bound,"A1 gain")
                    counts["extra_boundary"]+=1
                sharp[t]=max(sharp[t],curve0[1]-other[1])
                diff=(diff-1)&free
        for t in range(m+1):
            val=max(m**n-(m-r)**n-max(max(r-t,0)**n,m**n-(m-r+min(r,n*t))**n)
                    for r in range(m+1))
            need(max(sharp[:t+1])==pos*val,"one cut modulus")
            counts["sharp_moduli"]+=1
    return dict(counts)


def run(save):
    cases={}
    # k=0,1 require their own handling. All bit masks encode token sets in LE.
    cases["triple"]=literal(3,2,[3,5,6])
    need(cases["triple"][-1]<4,"pairwise intersection")
    cases["P1_one"]=literal(3,3,[1,7])
    cases["one_saturated_relax"]=curve(3,3,[2,3])
    need(cases["P1_one"]==(0,8,8) and cases["one_saturated_relax"]==(0,26,26),"P1")
    cases["tie_b1"]=literal(3,2,[1,3])
    need(cases["tie_b1"]==(0,5,6),"tie")
    cases["smaller_without_new_budget"]=[Language(9,H).values(2)[:3] for H in
                     ([1<<a for a in range(2,9)],[1<<a for a in range(2,9)]+[3])]
    need(cases["smaller_without_new_budget"]==[(0,32,32),(0,1,15)],"unstable restriction")
    cases["unequal_lengths"]=[Language(8,B).values(2) for B in ([3,12,48,192],[1,6,24,96])]
    need([v[1] for v in cases["unequal_lengths"]]==[16,16] and
         [v[-1] for v in cases["unequal_lengths"]]==[28,36],"profile restriction")
    cases["ordinal_threshold"]=[thresholds(9,B) for B in [[(0,2),(1,3)],[(2,6),(5,3)]]]
    need(cases["ordinal_threshold"][1][2]==45,"threshold reversal")
    for j in (1,2,3):
        m=4*j+1
        p=[[2]*m for _ in range(m)]
        for i in range(j):p[i][-1]-=1
        p[j][0]+=j
        A,B=onecut(p,j)
        need(A==B==2*(m*m-4*j*j)-j,"open TV ball")
        cases[f"tv_{m}"]=[A,B,2*m*m]
    cases["matching_with_loops"]=Language(9,[1,2]).values(2)
    need(cases["matching_with_loops"][2]==77,"loops")
    table=json.loads((OUT/"geometry.json").read_bytes())
    need(table["least_m_by_s"]==[4*s-isqrt(3*s*s+1) for s in range(1,81)],"integer threshold")
    # Independently compare floor-sqrt vs integer maximizer, not by using the real root.
    mismatch=[]
    for s in range(1,10001):
        a=2*s-isqrt(3*s*s+1)
        def least(a):
            x=2*s-a
            q=(x+1)//3
            return 2*(s-q)**2+q*q+2*a*q-s*s
        need(least(a)>=0 and (a==0 or least(a-1)<0),"sharp boundary")
        if isqrt(3*s*s)<isqrt(3*s*s+1):mismatch.append(s)
    cases["continuous_rounding_fails"]=mismatch
    stats=stability()
    data=dict(summary=stats,cases=cases)
    receipt("boundaries.json",data,save)
    print(data)


if __name__=="__main__":run("--save" in sys.argv)
